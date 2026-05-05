import logging
import sys

from typing import Dict, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as functional
import quatorch

from vggt.models.aggregator import Aggregator
from vggt.heads.dpt_head import DPTHead
from vggt.heads.camera_head import CameraHead

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

VGGT_IMG_SIZE = 518
PATCH_SIZE = 14
EMBED_DIM = 1024

SH_DEGREE = 2
SH_BASES = (SH_DEGREE + 1) ** 2
SH_CHANNELS = 3 * SH_BASES


@dataclass
class AvaOut:
    point_map: torch.Tensor
    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    means: torch.Tensor
    scales: torch.Tensor
    rotations: torch.Tensor
    opacities: torch.Tensor
    sh_coeffs: torch.Tensor


class AvaVGGT(nn.Module):
    def __init__(
        self,
        down_ratio=2,
        gs_feature_dim=128,
        gs_hidden_dim=64,
        sh_feature_dim=32,
        conf_thresh=5,
        gs_max_offset=0.25,
        gs_min_scale=0.0003,
        gs_max_scale=0.01,
    ):
        """
        AvaVGGT adds Gaussian splatting parameter prediction
        to the backbone VGGT model. It is designed to run on
        two GPUs due to memory constraints.
        """
        super().__init__()
        self.down_ratio = down_ratio
        self.conf_thresh = conf_thresh
        self.gs_max_offset = gs_max_offset
        self.gs_min_scale = gs_min_scale
        self.gs_max_scale = gs_max_scale

        self.aggregator = Aggregator(
            img_size=VGGT_IMG_SIZE, patch_size=PATCH_SIZE, embed_dim=EMBED_DIM
        )

        self.camera_head = CameraHead(dim_in=2 * EMBED_DIM)

        self.depth_head = DPTHead(
            dim_in=2 * EMBED_DIM,
            output_dim=2,
            activation="exp",
            conf_activation="expp1",
        )

        self.gs_feature_head = DPTHead(
            dim_in=2 * EMBED_DIM,
            down_ratio=self.down_ratio,
            features=gs_feature_dim,
            feature_only=True,
        )

        # map each param to it's dimensionality
        gs_proj_dim = {
            "offset": 3,  # 4d quats
            "rotation": 4,  # 4d quats
            "scale": 3,  # anisotropic scale
            "opacity": 1,  # scalar opacity
        }

        self.gs_proj_layers = nn.ModuleDict(
            {
                param: nn.Sequential(
                    nn.Conv2d(
                        in_channels=gs_feature_dim,
                        out_channels=gs_hidden_dim,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.GELU(),
                    nn.Conv2d(
                        in_channels=gs_hidden_dim,
                        out_channels=out_chan,
                        kernel_size=1,
                    ),
                )
                for param, out_chan in gs_proj_dim.items()
            }
        )

        # the sh prediction layers fuse rgb information, with ray viewing
        # direction information and the underlying Gaussian geometric features
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, sh_feature_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(sh_feature_dim // 2, sh_feature_dim, kernel_size=3, padding=1),
        )

        self.ray_encoder = nn.Sequential(
            nn.Conv2d(3, sh_feature_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(sh_feature_dim // 2, sh_feature_dim, kernel_size=1),
        )

        self.sh_fusion_layer = nn.Sequential(
            nn.Conv2d(
                gs_feature_dim + 2 * sh_feature_dim,
                gs_feature_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(gs_feature_dim, gs_feature_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(gs_feature_dim, SH_CHANNELS, kernel_size=1),
        )

    def load_backbone(self, checkpoint_path):
        vggt_state_dict = torch.load(checkpoint_path)

        aggregator_state_dict = self._extract_module(vggt_state_dict, "aggregator")
        self.aggregator.load_state_dict(aggregator_state_dict)

        camera_head_state_dict = self._extract_module(vggt_state_dict, "camera_head")
        self.camera_head.load_state_dict(camera_head_state_dict)

        depth_head_state_dict = self._extract_module(vggt_state_dict, "depth_head")
        self.depth_head.load_state_dict(depth_head_state_dict)

        for module in (self.aggregator, self.camera_head, self.depth_head):
            module.requires_grad_(False)

        logger.info("loaded backbone state dicts")

    def forward(self, imgs, ref_extrinsics, ref_intrinsics):
        """
        Args:
            imgs: torch.Tensor shape B, N, 3, H, W
        """
        batch_size, num_views, _, img_width, img_height = imgs.shape

        with torch.no_grad():
            agg_features, patch_start_idx = self.aggregator(imgs)

        with torch.amp.autocast("cuda", enabled=False):
            with torch.no_grad():
                camera_encodings = self.camera_head(agg_features)[-1]
                pred_extrinsics, _ = self._decode_cameras(camera_encodings)

                extrinsics = self._align_w2c(pred_extrinsics, ref_extrinsics)

                depth_map, depth_conf = self.depth_head(
                    agg_features,
                    images=imgs,
                    patch_start_idx=patch_start_idx,
                )

                depth_conf = functional.interpolate(
                    depth_conf.squeeze(-1),
                    mode="bilinear",
                    scale_factor=(1 / self.down_ratio),
                )
                depth_conf = depth_conf > self.conf_thresh

                depth_map = functional.interpolate(
                    depth_map.squeeze(-1),
                    mode="bilinear",
                    scale_factor=(1 / self.down_ratio),
                )

                _, _, height, width = depth_map.shape
                if height != VGGT_IMG_SIZE // self.down_ratio:
                    raise ValueError(
                        f"Output does not match expected down"
                        f"sampled size: {height} vs {VGGT_IMG_SIZE // self.down_ratio}"
                    )

                point_map = self._unproject_maps(
                    depth_map, extrinsics[:, :6], ref_intrinsics[:, :6]
                )

            gs_feature_map = self.gs_feature_head(
                agg_features,
                images=imgs,
                patch_start_idx=patch_start_idx,
            )

            flat_gs_feature_map = gs_feature_map.reshape(
                batch_size * num_views, -1, height, width
            )

            offset_map = self.gs_proj_layers["offset"](flat_gs_feature_map)
            offsets = offset_map.permute(0, 2, 3, 1)
            offsets = functional.tanh(offsets) * self.gs_max_offset
            means = point_map + offsets

            rotation_map = self.gs_proj_layers["rotation"](flat_gs_feature_map)
            rotations = rotation_map.permute(0, 2, 3, 1)
            rotations = functional.normalize(rotations, dim=-1)
            rotations = rotations.reshape(batch_size, num_views, height, width, 4)
            # we may need standardize this because two different quats can
            # represent the same rotation which could lead to unstable training

            scale_map = self.gs_proj_layers["scale"](flat_gs_feature_map)
            scales = scale_map.permute(0, 2, 3, 1)
            scales = self.gs_min_scale + (
                self.gs_max_scale - self.gs_min_scale
            ) * functional.sigmoid(scales)
            # may need to add a min scale if we find them disappearing
            # or clamping if they are exploading
            scales = scales.reshape(batch_size, num_views, height, width, 3)

            opacity_map = self.gs_proj_layers["opacity"](flat_gs_feature_map)
            opacities = opacity_map.permute(0, 2, 3, 1)
            opacities = functional.sigmoid(opacities)
            opacities = opacities.reshape(batch_size, num_views, height, width, 1)
            opacities = opacities * depth_conf.unsqueeze(-1)

            ray_dirs = self._ray_directions(
                ref_intrinsics[:, :6], extrinsics[:, :6], height, width
            )
            flat_ray_dirs = ray_dirs.permute(0, 1, 4, 2, 3).reshape(
                batch_size * num_views, 3, height, width
            )

            flat_rgb = imgs.reshape(
                batch_size * num_views, 3, VGGT_IMG_SIZE, VGGT_IMG_SIZE
            )
            flat_rgb = functional.interpolate(
                flat_rgb,
                mode="bilinear",
                scale_factor=(1 / self.down_ratio),
            )

            rgb_features = self.rgb_encoder(flat_rgb)
            ray_features = self.ray_encoder(flat_ray_dirs)
            sh_coeffs = self.sh_fusion_layer(
                torch.cat([flat_gs_feature_map, rgb_features, ray_features], dim=1)
            )
            sh_coeffs = sh_coeffs.permute(0, 2, 3, 1).reshape(
                batch_size, num_views, height, width, SH_CHANNELS
            )

            return AvaOut(
                point_map=point_map,
                extrinsics=extrinsics,
                intrinsics=ref_intrinsics,
                means=means.reshape(batch_size, -1, 3),
                scales=scales.reshape(batch_size, -1, 3),
                rotations=rotations.reshape(batch_size, -1, 4),
                opacities=opacities.reshape(batch_size, -1, 1),
                sh_coeffs=sh_coeffs.reshape(batch_size, -1, SH_CHANNELS),
            )

    def _decode_cameras(
        self,
        camera_encodings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, num_views, _ = camera_encodings.shape
        device = camera_encodings.device

        transl_vec = camera_encodings[..., :3]
        flat_encodings = camera_encodings.reshape(-1, camera_encodings.shape[-1])

        # carefully creating the quat object based on the specified format
        # of the values predicted by the model
        rot_quat = quatorch.Quaternion(
            w=flat_encodings[:, 6],
            x=flat_encodings[:, 3],
            y=flat_encodings[:, 4],
            z=flat_encodings[:, 5],
        )
        rot_mat = (
            rot_quat.normalize()
            .to_rotation_matrix()
            .reshape(batch_size, num_views, 3, 3)
        )

        extrinsics = torch.cat([rot_mat, transl_vec.unsqueeze(-1)], dim=-1)

        fov_y, fov_x = camera_encodings[..., 7], camera_encodings[..., 8]
        height = VGGT_IMG_SIZE // self.down_ratio
        width = VGGT_IMG_SIZE // self.down_ratio
        fy = (height / 2.0) / torch.tan(fov_y / 2.0)
        fx = (width / 2.0) / torch.tan(fov_x / 2.0)

        intrinsics = torch.zeros(
            batch_size, num_views, 3, 3, device=device, dtype=camera_encodings.dtype
        )

        intrinsics[..., 0, 0] = fx
        intrinsics[..., 1, 1] = fy
        intrinsics[..., 0, 2] = width / 2.0
        intrinsics[..., 1, 2] = height / 2.0
        intrinsics[..., 2, 2] = 1.0

        return extrinsics, intrinsics

    def _align_w2c(self, w2c_pred, w2c_sample):
        def camera_centers(w2c: torch.Tensor) -> torch.Tensor:
            rot = w2c[..., :3]
            transl = w2c[..., 3]
            return -(rot.transpose(-1, -2) @ transl.unsqueeze(-1)).squeeze(-1)

        pred_centers = camera_centers(w2c_pred)
        sample_centers = camera_centers(w2c_sample[:, :6])

        sample_centroid = sample_centers.mean(dim=1, keepdim=True)
        pred_centroid = pred_centers.mean(dim=1, keepdim=True)

        sample_centered = sample_centers - sample_centroid
        pred_centered = pred_centers - pred_centroid

        covariance = sample_centered.transpose(-1, -2) @ pred_centered
        u, _, v_t = torch.linalg.svd(covariance)

        reflection_fix = (
            torch.eye(3, device=w2c_sample.device, dtype=w2c_sample.dtype)
            .expand(w2c_sample.shape[0], -1, -1)
            .clone()
        )
        reflection_fix[:, -1, -1] = torch.sign(
            torch.linalg.det(v_t.transpose(-1, -2) @ u.transpose(-1, -2))
        )

        align_rot = v_t.transpose(-1, -2) @ reflection_fix @ u.transpose(-1, -2)
        aligned_sample = (align_rot @ sample_centered.transpose(-1, -2)).transpose(
            -1, -2
        )
        scale = (pred_centered * aligned_sample).sum(
            dim=(-1, -2)
        ) / aligned_sample.square().sum(dim=(-1, -2)).clamp_min(
            torch.finfo(w2c_sample.dtype).eps
        )
        align_transl = pred_centroid.squeeze(1) - scale[:, None] * (
            align_rot @ sample_centroid.transpose(-1, -2)
        ).squeeze(-1)

        sample_rot = w2c_sample[..., :3]
        sample_transl = w2c_sample[..., 3]

        aligned_rot = sample_rot @ align_rot.transpose(-1, -2)[:, None, :, :]
        aligned_transl = scale[:, None, None] * sample_transl - (
            aligned_rot @ align_transl[:, None, :, None]
        ).squeeze(-1)

        return torch.cat([aligned_rot, aligned_transl.unsqueeze(-1)], dim=-1)

    def _unproject_maps(
        self,
        depth_map: torch.Tensor,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = depth_map.device

        # convert depth maps to points in the local camera coordinate frame
        batch_size, num_views, height, width = depth_map.shape
        z = depth_map

        # The reference intrinsics are defined on the full 518x518 image grid,
        # so rescale them to the actual depth-map resolution before unprojecting.
        scale_x = width / VGGT_IMG_SIZE
        scale_y = height / VGGT_IMG_SIZE

        # we add extra dimensions to enable broadcasting
        fx = intrinsics[..., 0, 0].unsqueeze(-1).unsqueeze(-1) * scale_x
        fy = intrinsics[..., 1, 1].unsqueeze(-1).unsqueeze(-1) * scale_y
        cx = intrinsics[..., 0, 2].unsqueeze(-1).unsqueeze(-1) * scale_x
        cy = intrinsics[..., 1, 2].unsqueeze(-1).unsqueeze(-1) * scale_y

        v_range = torch.arange(height, device=device, dtype=depth_map.dtype)
        u_range = torch.arange(width, device=device, dtype=depth_map.dtype)

        v, u = torch.meshgrid(v_range, u_range, indexing="ij")
        u = u.view(1, 1, height, width)
        v = v.view(1, 1, height, width)

        x = z * (u - cx) / fx
        y = z * (v - cy) / fy

        # flatten for fast matrix multiplication
        cam_points = torch.stack([x, y, z], dim=-1).reshape(
            batch_size, num_views, -1, 3
        )

        # find the camera centers in the world coordinate frame
        # rotation matrix is orthogonal so it's transpose it
        # it's inverse
        cam_rot = extrinsics[..., :3, :3]
        cam_transl = extrinsics[..., :3, 3]

        world_points = (cam_points - cam_transl.unsqueeze(-2)) @ cam_rot

        return world_points.reshape(batch_size, num_views, height, width, 3)

    def _ray_directions(
        self, intrinsics: torch.Tensor, extrinsics: torch.Tensor, height, width
    ):
        batch_size, num_views, _, _ = intrinsics.shape
        device = intrinsics.device

        scale_x = width / VGGT_IMG_SIZE
        scale_y = height / VGGT_IMG_SIZE

        # we add extra dimensions to enable broadcasting
        fx = intrinsics[..., 0, 0].unsqueeze(-1).unsqueeze(-1) * scale_x
        fy = intrinsics[..., 1, 1].unsqueeze(-1).unsqueeze(-1) * scale_y
        cx = intrinsics[..., 0, 2].unsqueeze(-1).unsqueeze(-1) * scale_x
        cy = intrinsics[..., 1, 2].unsqueeze(-1).unsqueeze(-1) * scale_y

        v_range = torch.arange(height, device=device)
        u_range = torch.arange(width, device=device)

        v, u = torch.meshgrid(v_range, u_range, indexing="ij")
        u = u.view(1, 1, height, width)
        v = v.view(1, 1, height, width)

        unit_depth = torch.ones((batch_size, num_views, height, width), device=device)
        # B, N, H, W, 3
        cam_ray = torch.stack(
            [
                (u - cx) / fx,
                (v - cy) / fy,
                unit_depth,
            ],
            dim=-1,
        )

        w2c_rot = extrinsics[..., :3, :3]
        c2w_rot = w2c_rot.transpose(-1, -2)
        world_ray = torch.einsum("bnij,bnhwj->bnhwi", c2w_rot, cam_ray)

        return functional.normalize(world_ray, dim=-1)

    def _extract_module(self, state_dict: Dict[str, torch.Tensor], name: str):
        return {
            key.removeprefix(name + "."): value
            for key, value in state_dict.items()
            if key.startswith(name)
        }
