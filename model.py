import logging
import sys

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as functional
import quatorch

from util import orient
from vggt.models.aggregator import Aggregator
from vggt.heads.dpt_head import DPTHead
from vggt.heads.camera_head import CameraHead

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

IMG_SIZE = 518
PATCH_SIZE = 14
EMBED_DIM = 1024

GS_FEATURE_DIM = 128
GS_PROJ_HIDDEN_CHAN = 64
SH_FEATURE_DIM = 32

SH_DEGREE = 2
SH_BASES = (SH_DEGREE + 1) ** 2
SH_CHANNELS = 3 * SH_BASES

GS_MIN_SCALE = 0.0003
GS_MAX_SCALE = 0.02
GS_MAX_OFFSET = 0.25

DOWN_SAMPLE = 3

CONF_THRESH = 3


class AvaVGGT(nn.Module):
    def __init__(self, dev_a: torch.device, dev_b: torch.device):
        """
        AvaVGGT adds Gaussian splatting parameter prediction
        to the backbone VGGT model. It is designed to run on
        two GPUs due to memory constraints.
        """
        super().__init__()

        self.dev_a = dev_a
        self.dev_b = dev_b

        # pre-trained modules, includes VGGT aggregator backbone
        # which apply many blocks of alternating frame and global
        # attention.
        self.aggregator = Aggregator(
            img_size=IMG_SIZE, patch_size=PATCH_SIZE, embed_dim=EMBED_DIM
        )
        self.aggregator.to(self.dev_a)

        # start with two pre-trained head, the camera which has a series
        # of transformer blocks, and the depth head which follows
        # the DPT architecture decoder which is has a convolution structure
        self.camera_head = CameraHead(dim_in=2 * EMBED_DIM)
        self.camera_head.to(self.dev_a)

        self.depth_head = DPTHead(
            dim_in=2 * EMBED_DIM,
            output_dim=2,
            activation="exp",
            conf_activation="expp1",
        )
        self.depth_head.to(self.dev_a)

        self.gs_feature_head = DPTHead(
            dim_in=2 * EMBED_DIM,
            down_ratio=DOWN_SAMPLE,
            features=GS_FEATURE_DIM,
            feature_only=True,
        )
        self.gs_feature_head.to(self.dev_a)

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
                        in_channels=GS_FEATURE_DIM,
                        out_channels=GS_PROJ_HIDDEN_CHAN,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.GELU(),
                    nn.Conv2d(
                        in_channels=GS_PROJ_HIDDEN_CHAN,
                        out_channels=out_chan,
                        kernel_size=1,
                    ),
                )
                for param, out_chan in gs_proj_dim.items()
            }
        )
        self.gs_proj_layers.to(self.dev_b)

        # the sh prediction layers fuse rgb information, with ray viewing
        # direction information and the underlying Gaussian geometric features
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, SH_FEATURE_DIM // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(SH_FEATURE_DIM // 2, SH_FEATURE_DIM, kernel_size=3, padding=1),
        )
        self.rgb_encoder.to(self.dev_b)

        # use a kernel size of 1 because we mostly just want to do a pixel wise
        # linear transformation and don't really care about rays in the neighborhood
        self.ray_encoder = nn.Sequential(
            nn.Conv2d(3, SH_FEATURE_DIM // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(SH_FEATURE_DIM // 2, SH_FEATURE_DIM, kernel_size=1),
        )
        self.ray_encoder.to(self.dev_b)

        self.sh_fusion_layer = nn.Sequential(
            nn.Conv2d(
                GS_FEATURE_DIM + 2 * SH_FEATURE_DIM,
                GS_FEATURE_DIM,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(GS_FEATURE_DIM, GS_FEATURE_DIM, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(GS_FEATURE_DIM, SH_CHANNELS, kernel_size=1),
        )
        self.sh_fusion_layer.to(self.dev_b)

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

    def forward(self, imgs: torch.Tensor):
        """
        Args:
            imgs: torch.Tensor shape B, N, 3, H, W
        """
        batch_size, num_views, _, img_width, img_height = imgs.shape

        with torch.no_grad():
            agg_features, patch_start_idx = self.aggregator(imgs)

        gs_param_maps = {}

        with torch.amp.autocast("cuda", enabled=False):
            with torch.no_grad():
                camera_encodings = self.camera_head(agg_features)[-1]

                extrinsics, intrinsics = self._decode_cameras(
                    camera_encodings, img_size=(IMG_SIZE, IMG_SIZE), device=self.dev_a
                )

                depth_map, depth_conf = self.depth_head(
                    agg_features,
                    images=imgs,
                    patch_start_idx=patch_start_idx,
                )

                depth_conf = functional.interpolate(
                    depth_conf.squeeze(-1),
                    mode="bilinear",
                    scale_factor=(1 / DOWN_SAMPLE),
                )
                depth_conf = (depth_conf > CONF_THRESH).to(self.dev_b)

                depth_map = functional.interpolate(
                    depth_map.squeeze(-1),
                    mode="bilinear",
                    scale_factor=(1 / DOWN_SAMPLE),
                )
                _, _, height, width = depth_map.shape

                point_map, oriented_extrinsics = self._unproject_maps(
                    depth_map, extrinsics, intrinsics
                )
                intrinsics = intrinsics.to(self.dev_b, non_blocking=True)
                oriented_extrinsics = oriented_extrinsics.to(
                    self.dev_b, non_blocking=True
                )
                base_means = point_map.to(self.dev_b, non_blocking=True)

            gs_feature_map = self.gs_feature_head(
                agg_features,
                images=imgs,
                patch_start_idx=patch_start_idx,
            )
            gs_feature_map = gs_feature_map.to(self.dev_b, non_blocking=True)

            imgs = imgs.to(self.dev_b, non_blocking=True)

            # flatten the batch and frame dimension to project and
            # normalize all at once
            flat_gs_feature_map = gs_feature_map.reshape(
                batch_size * num_views, -1, height, width
            )

            offset_map = self.gs_proj_layers["offset"](flat_gs_feature_map)
            offsets = offset_map.permute(0, 2, 3, 1)
            offsets = functional.tanh(offsets) * GS_MAX_OFFSET
            gs_param_maps["means"] = base_means + offsets

            rotation_map = self.gs_proj_layers["rotation"](flat_gs_feature_map)
            rotations = rotation_map.permute(0, 2, 3, 1)
            rotations = functional.normalize(rotations, dim=-1)
            gs_param_maps["rotations"] = rotations.reshape(
                batch_size, num_views, height, width, 4
            )
            # we may need standardize this because two different quats can
            # represent the same rotation which could lead to unstable training

            scale_map = self.gs_proj_layers["scale"](flat_gs_feature_map)
            scales = scale_map.permute(0, 2, 3, 1)
            scales = GS_MIN_SCALE + (GS_MAX_SCALE - GS_MIN_SCALE) * functional.sigmoid(
                scales
            )
            # may need to add a min scale if we find them disappearing
            # or clamping if they are exploading
            gs_param_maps["scales"] = scales.reshape(
                batch_size, num_views, height, width, 3
            )

            opacity_map = self.gs_proj_layers["opacity"](flat_gs_feature_map)
            opacities = opacity_map.permute(0, 2, 3, 1)
            opacities = functional.sigmoid(opacities)
            opacities = opacities.reshape(batch_size, num_views, height, width, 1)
            gs_param_maps["opacities"] = opacities * depth_conf.unsqueeze(-1)

            ray_dirs = self._ray_directions(
                intrinsics, oriented_extrinsics, height, width
            )
            flat_ray_dirs = ray_dirs.permute(0, 1, 4, 2, 3).reshape(
                batch_size * num_views, 3, height, width
            )

            flat_rgb = imgs.reshape(batch_size * num_views, 3, IMG_SIZE, IMG_SIZE)
            flat_rgb = functional.interpolate(
                flat_rgb,
                mode="bilinear",
                scale_factor=(1 / DOWN_SAMPLE),
            )

            rgb_features = self.rgb_encoder(flat_rgb)
            ray_features = self.ray_encoder(flat_ray_dirs)
            sh_coeffs = self.sh_fusion_layer(
                torch.cat([flat_gs_feature_map, rgb_features, ray_features], dim=1)
            )
            gs_param_maps["sh_coeffs"] = sh_coeffs.permute(0, 2, 3, 1).reshape(
                batch_size, num_views, height, width, SH_CHANNELS
            )

        gs_params = {
            param: map.reshape(batch_size, -1, map.shape[-1])
            for param, map in gs_param_maps.items()
        }

        return {
            **gs_params,
            "extrinsics": oriented_extrinsics,
            "intrinsics": intrinsics,
            "depth_conf": depth_conf,
        }

    def _decode_cameras(
        self,
        camera_encodings: torch.Tensor,
        img_size: Tuple[int, int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert camera encodings to extrinsic and intrinsic matrices

        Args:
            camera_encodings (torch.Tensor): encoded camera parameters
                with expected shape of (B, N, 9) where B is the batch size,
                N is the number of views, and 9 is a vector containing an
                absolute position 3 vector, a 4 vector rotation
                quaternion and a 2 vector containing the horizontal and vertical
                field of view.
            img_size (Tuple[int, int]): height and width of the input images, used
                to calculate the intrinsic matrix values. Assumed to be the same
                for all images.
        Returns:
            extrinsics (torch.Tensor): the world-to-camera matrices with shape
                (B, N, 3, 4)
            intrinsics (torch.Tensor): the camera parameters with shape (B, N, 3, 3)
        """
        batch_size, num_views, _ = camera_encodings.shape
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
        height, width = img_size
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

    def _unproject_maps(
        self,
        depth_map: torch.Tensor,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Using camera parameters, convert the depth map to 3D point maps
        for each view and correctly orient the world coordinate frame.

        Args:
            depth_map (torch.Tensor): The depth maps with expected
                shape (B, N, S, S) where B is the batch size, N is
                the number of views, S is the image size (square), and
                the final 1 is just there for some reason
            extrinsics (torch.Tensor): Extrinsic camera parameters
                as a standard world-to-camera matrix, expected shape of (B, N, 3, 4)
            intrinsics (torch.Tensor): Intrinsic camera parameters
                as standard matrix,
                expected shape of (B, N, 3, 3)

        Returns:
            point_map (torch.Tensor): Point maps with shape (B, N, S, S, 3)
                where B is the batch size, N is the number of views, S is the
                image size and 3 is the 3D coordinates
            oriented_extrinsics (torch.Tensor): Camera extrinsics in the
                oriented coordinate frame with shape (B, N, 3, 4)
        """
        device = depth_map.device

        # convert depth maps to points in the local camera coordinate frame
        batch_size, num_views, height, width = depth_map.shape
        z = depth_map

        # we add extra dimensions to enable broadcasting
        fx = intrinsics[..., 0, 0].unsqueeze(-1).unsqueeze(-1) / DOWN_SAMPLE
        fy = intrinsics[..., 1, 1].unsqueeze(-1).unsqueeze(-1) / DOWN_SAMPLE
        cx = intrinsics[..., 0, 2].unsqueeze(-1).unsqueeze(-1) / DOWN_SAMPLE
        cy = intrinsics[..., 1, 2].unsqueeze(-1).unsqueeze(-1) / DOWN_SAMPLE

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

        oriented_extrinsics, orientation_matrix = orient(cam_rot, cam_transl)
        linear = orientation_matrix[:, :3, :3]
        translation = orientation_matrix[:, :3, 3]

        oriented_points = world_points @ linear.transpose(-1, -2).unsqueeze(1)
        oriented_points = oriented_points + translation[:, None, None, :]

        return (
            oriented_points.reshape(batch_size, num_views, height, width, 3),
            oriented_extrinsics,
        )

    def _ray_directions(
        self, intrinsics: torch.Tensor, extrinsics: torch.Tensor, height, width
    ):
        """
        Build a normalized world-space ray direction for every image pixel.

        Args:
            intrinsics (torch.Tensor): Camera intrinsic matrices with shape
                (B, N, 3, 3), where B is the batch size and N is the number
                of views.
            extrinsics (torch.Tensor): World-to-camera extrinsic matrices with
                shape (B, N, 3, 4). Only the rotation block is used here to
                rotate camera-space rays into world space.

        Returns:
            torch.Tensor: Unit ray directions in world coordinates with shape
                (B, N, H, W, 3), where H and W are both `IMG_SIZE`.
        """
        batch_size, num_views, _, _ = intrinsics.shape
        device = intrinsics.device
        dtype = intrinsics.dtype

        # we add extra dimensions to enable broadcasting
        fx = intrinsics[..., 0, 0].unsqueeze(-1).unsqueeze(-1)
        fy = intrinsics[..., 1, 1].unsqueeze(-1).unsqueeze(-1)
        cx = intrinsics[..., 0, 2].unsqueeze(-1).unsqueeze(-1)
        cy = intrinsics[..., 1, 2].unsqueeze(-1).unsqueeze(-1)

        v_range = torch.arange(height, device=device, dtype=dtype)
        u_range = torch.arange(width, device=device, dtype=dtype)

        v, u = torch.meshgrid(v_range, u_range, indexing="ij")
        u = u.view(1, 1, height, width)
        v = v.view(1, 1, height, width)

        unit_depth = torch.ones(
            (batch_size, num_views, height, width), device=device, dtype=dtype
        )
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
