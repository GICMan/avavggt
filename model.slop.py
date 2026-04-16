from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.models.aggregator import Aggregator
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.rotation import standardize_quaternion


class DensePredictionProjector(nn.Module):
    """Project shared DPT features into dense Gaussian attributes."""

    def __init__(
        self, in_channels: int, out_channels: int, hidden_channels: int = 128
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class SHResidualHead(nn.Module):
    """
    Predict SH coefficients with direct RGB residual features.

    The base DPT decoder provides multiscale geometry-aware features. We then fuse:
    - decoded dense features
    - a shallow RGB encoder
    - per-pixel ray-direction features
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int,
        sh_degree: int,
        feature_dim: int = 256,
    ) -> None:
        super().__init__()
        self.sh_degree = sh_degree
        self.num_sh_bases = (sh_degree + 1) ** 2
        self.out_channels = 3 * self.num_sh_bases

        self.base = DPTHead(
            dim_in=dim_in,
            patch_size=patch_size,
            features=feature_dim,
            feature_only=True,
        )

        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, feature_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_dim // 2, feature_dim, kernel_size=3, padding=1),
        )
        self.ray_encoder = nn.Sequential(
            nn.Conv2d(3, feature_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(feature_dim // 2, feature_dim, kernel_size=1),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(feature_dim * 3, feature_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
        )
        self.output = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_dim, self.out_channels, kernel_size=1),
        )

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor],
        images: torch.Tensor,
        ray_dirs_world: torch.Tensor,
        patch_start_idx: int,
    ) -> torch.Tensor:
        base_features = self.base(
            aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
        )
        bsz, num_views, channels, height, width = base_features.shape

        flat_base = base_features.reshape(bsz * num_views, channels, height, width)
        flat_rgb = images.reshape(bsz * num_views, 3, height, width)
        flat_rays = ray_dirs_world.permute(0, 1, 4, 2, 3).reshape(
            bsz * num_views, 3, height, width
        )

        rgb_features = self.rgb_encoder(flat_rgb)
        ray_features = self.ray_encoder(flat_rays)
        fused = self.fusion(torch.cat([flat_base, rgb_features, ray_features], dim=1))

        sh_coeffs = self.output(fused)
        sh_coeffs = sh_coeffs.reshape(bsz, num_views, self.out_channels, height, width)
        return sh_coeffs.permute(0, 1, 3, 4, 2).contiguous()


class AvaVGGT(nn.Module):
    """
    VGGT-based feed-forward anisotropic Gaussian predictor for the ava-256 dataset.

    Input:
        images: [B, 6, 3, H, W] or [6, 3, H, W]

    Output:
        Dictionary containing camera, depth, and Gaussian parameters in both dense and
        flattened forms. Flattened tensors use `gaussian_mask` to indicate valid pixels.
    """

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 1024,
        num_views: int = 6,
        sh_degree: int = 2,
        gaussian_feature_dim: int = 256,
        confidence_threshold: float = 1.5,
        min_depth: float = 1e-3,
        mean_perturbation_scale: float = 0.05,
        min_scale: float = 1e-4,
        max_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.confidence_threshold = confidence_threshold
        self.min_depth = min_depth
        self.mean_perturbation_scale = mean_perturbation_scale
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.sh_degree = sh_degree
        self.num_sh_bases = (sh_degree + 1) ** 2

        dim_in = 2 * embed_dim

        self.aggregator = Aggregator(
            img_size=img_size, patch_size=patch_size, embed_dim=embed_dim
        )
        self.camera_head = CameraHead(dim_in=dim_in)
        self.depth_head = DPTHead(
            dim_in=dim_in,
            patch_size=patch_size,
            output_dim=2,
            activation="exp",
            conf_activation="expp1",
        )
        self.gaussian_feature_head = DPTHead(
            dim_in=dim_in,
            patch_size=patch_size,
            features=gaussian_feature_dim,
            feature_only=True,
        )
        self.sh_head = SHResidualHead(
            dim_in=dim_in,
            patch_size=patch_size,
            sh_degree=sh_degree,
            feature_dim=gaussian_feature_dim,
        )

        self.rotation_projector = DensePredictionProjector(gaussian_feature_dim, 4)
        self.scale_projector = DensePredictionProjector(gaussian_feature_dim, 3)
        self.opacity_projector = DensePredictionProjector(gaussian_feature_dim, 1)
        self.mean_offset_projector = DensePredictionProjector(gaussian_feature_dim, 3)

    @staticmethod
    def _normalize_checkpoint_state_dict(
        checkpoint: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model", "model_state_dict", "module", "network"):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    checkpoint = value
                    break

        if not isinstance(checkpoint, dict):
            raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)!r}")

        state_dict = {}
        for key, value in checkpoint.items():
            if not isinstance(value, torch.Tensor):
                continue
            normalized = key
            for prefix in ("module.", "model."):
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix) :]
            state_dict[normalized] = value
        return state_dict

    @staticmethod
    def _slice_module_state_dict(
        state_dict: Dict[str, torch.Tensor],
        module_name: str,
    ) -> Dict[str, torch.Tensor]:
        prefix = f"{module_name}."
        return {
            key[len(prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }

    def freeze_aggregator(self) -> None:
        self.aggregator.requires_grad_(False)
        self.aggregator.eval()

    def initialize_from_vggt_state_dict(
        self,
        state_dict: Dict[str, Any],
        freeze_aggregator: bool = True,
    ) -> Dict[str, Any]:
        normalized_state_dict = self._normalize_checkpoint_state_dict(state_dict)

        load_report = {}
        for module_name in ("aggregator", "camera_head", "depth_head"):
            module_state_dict = self._slice_module_state_dict(
                normalized_state_dict, module_name
            )
            if not module_state_dict:
                raise KeyError(
                    f"Missing `{module_name}` weights in the provided VGGT checkpoint."
                )

            module = getattr(self, module_name)
            missing, unexpected = module.load_state_dict(
                module_state_dict, strict=False
            )
            load_report[module_name] = {
                "loaded_keys": len(module_state_dict),
                "missing_keys": missing,
                "unexpected_keys": unexpected,
            }

        if freeze_aggregator:
            self.freeze_aggregator()

        return load_report

    def initialize_from_vggt_checkpoint(
        self,
        checkpoint_path: str | Path,
        freeze_aggregator: bool = True,
        map_location: str = "cpu",
    ) -> Dict[str, Any]:
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        return self.initialize_from_vggt_state_dict(
            checkpoint,
            freeze_aggregator=freeze_aggregator,
        )

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        if images.ndim == 4:
            images = images.unsqueeze(0)

        if images.ndim != 5:
            raise ValueError(
                f"Expected images with shape [B, S, 3, H, W], got {tuple(images.shape)}"
            )

        if images.shape[1] != self.num_views:
            raise ValueError(
                f"AvaVGGT expects exactly {self.num_views} views, got {images.shape[1]}"
            )

        bsz, num_views, _, height, width = images.shape
        aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            pose_enc_list = self.camera_head(aggregated_tokens_list)
            pose_enc = pose_enc_list[-1]

            depth, depth_conf = self.depth_head(
                aggregated_tokens_list,
                images=images,
                patch_start_idx=patch_start_idx,
            )

            extrinsics, intrinsics = pose_encoding_to_extri_intri(
                pose_enc,
                image_size_hw=(height, width),
                pose_encoding_type="absT_quaR_FoV",
            )

            ray_dirs_world = self._build_world_ray_directions(
                intrinsics, extrinsics, height, width
            )
            gaussian_features = self.gaussian_feature_head(
                aggregated_tokens_list,
                images=images,
                patch_start_idx=patch_start_idx,
            )

            flat_features = gaussian_features.reshape(
                bsz * num_views,
                gaussian_features.shape[2],
                height,
                width,
            )
            rotation_map = self.rotation_projector(flat_features)
            scale_map = self.scale_projector(flat_features)
            opacity_map = self.opacity_projector(flat_features)
            mean_offset_map = self.mean_offset_projector(flat_features)

            rotations = self._activate_rotations(
                rotation_map, bsz, num_views, height, width
            )
            scales = self._activate_scales(scale_map, bsz, num_views, height, width)
            opacity = self._activate_opacity(opacity_map, bsz, num_views, height, width)
            mean_offsets_cam = self._activate_mean_offsets(
                mean_offset_map, bsz, num_views, height, width
            )

            dense_sh_coeffs = self.sh_head(
                aggregated_tokens_list,
                images=images,
                ray_dirs_world=ray_dirs_world,
                patch_start_idx=patch_start_idx,
            )

            base_means = self._unproject_depth_maps(
                depth.squeeze(-1), intrinsics, extrinsics
            )
            mean_offsets_world = self._camera_offsets_to_world(
                mean_offsets_cam, extrinsics
            )
            means = base_means + mean_offsets_world

        gaussian_mask = (depth.squeeze(-1) > self.min_depth) & (
            depth_conf >= self.confidence_threshold
        )
        gaussian_confidence = depth_conf

        flattened = self._flatten_gaussians(
            means=means,
            rotations=rotations,
            scales=scales,
            opacity=opacity,
            sh_coeffs=dense_sh_coeffs,
            mask=gaussian_mask,
            confidence=gaussian_confidence,
            base_means=base_means,
            mean_offsets=mean_offsets_world,
        )

        return {
            "pose_enc": pose_enc,
            "pose_enc_list": pose_enc_list,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "depth": depth,
            "depth_conf": depth_conf,
            "gaussian_means": means,
            "gaussian_base_means": base_means,
            "gaussian_mean_offsets": mean_offsets_world,
            "gaussian_rotations": rotations,
            "gaussian_scales": scales,
            "gaussian_opacity": opacity,
            "gaussian_sh_coeffs": dense_sh_coeffs,
            "gaussian_ray_dirs": ray_dirs_world,
            "gaussian_mask": gaussian_mask,
            "gaussian_confidence": gaussian_confidence,
            **flattened,
        }

    def _activate_rotations(
        self,
        rotation_map: torch.Tensor,
        bsz: int,
        num_views: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        rotations = rotation_map.permute(0, 2, 3, 1)
        rotations = F.normalize(rotations, dim=-1, eps=1e-6)
        rotations = standardize_quaternion(rotations)
        return rotations.reshape(bsz, num_views, height, width, 4)

    def _activate_scales(
        self,
        scale_map: torch.Tensor,
        bsz: int,
        num_views: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        scales = F.softplus(scale_map.permute(0, 2, 3, 1)) + self.min_scale
        scales = scales.clamp(max=self.max_scale)
        return scales.reshape(bsz, num_views, height, width, 3)

    def _activate_opacity(
        self,
        opacity_map: torch.Tensor,
        bsz: int,
        num_views: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        opacity = torch.sigmoid(opacity_map.permute(0, 2, 3, 1))
        return opacity.reshape(bsz, num_views, height, width, 1)

    def _activate_mean_offsets(
        self,
        mean_offset_map: torch.Tensor,
        bsz: int,
        num_views: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        offsets = (
            torch.tanh(mean_offset_map.permute(0, 2, 3, 1))
            * self.mean_perturbation_scale
        )
        return offsets.reshape(bsz, num_views, height, width, 3)

    def _flatten_gaussians(
        self, **dense_tensors: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        flattened = {}
        for key, value in dense_tensors.items():
            flattened[f"flat_{key}"] = value.reshape(
                value.shape[0], -1, *value.shape[4:]
            )
        return flattened

    def _build_world_ray_directions(
        self,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        device = intrinsics.device
        dtype = intrinsics.dtype

        ys, xs = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing="ij",
        )

        xs = xs[None, None]
        ys = ys[None, None]

        fx = intrinsics[..., 0, 0][..., None, None]
        fy = intrinsics[..., 1, 1][..., None, None]
        cx = intrinsics[..., 0, 2][..., None, None]
        cy = intrinsics[..., 1, 2][..., None, None]

        ones = torch.ones(
            intrinsics.shape[:2] + (height, width),
            device=device,
            dtype=dtype,
        )
        ray_cam = torch.stack(
            [
                ((xs - cx) / fx).expand_as(ones),
                ((ys - cy) / fy).expand_as(ones),
                ones,
            ],
            dim=-1,
        )
        ray_cam = F.normalize(ray_cam, dim=-1, eps=1e-6)

        rotation_world_to_cam = extrinsics[..., :3]
        rotation_cam_to_world = rotation_world_to_cam.transpose(-1, -2)
        ray_world = torch.einsum("bsij,bshwj->bshwi", rotation_cam_to_world, ray_cam)
        return F.normalize(ray_world, dim=-1, eps=1e-6)

    def _unproject_depth_maps(
        self,
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> torch.Tensor:
        bsz, num_views, height, width = depth.shape
        device = depth.device
        dtype = depth.dtype

        ys, xs = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing="ij",
        )

        xs = xs[None, None]
        ys = ys[None, None]

        fx = intrinsics[..., 0, 0][..., None, None]
        fy = intrinsics[..., 1, 1][..., None, None]
        cx = intrinsics[..., 0, 2][..., None, None]
        cy = intrinsics[..., 1, 2][..., None, None]

        x_cam = (xs - cx) * depth / fx
        y_cam = (ys - cy) * depth / fy
        z_cam = depth
        cam_points = torch.stack([x_cam, y_cam, z_cam], dim=-1)

        rotation_world_to_cam = extrinsics[..., :3]
        translation_world_to_cam = extrinsics[..., :3, 3]
        rotation_cam_to_world = rotation_world_to_cam.transpose(-1, -2)
        translation_cam_to_world = -torch.einsum(
            "bsij,bsj->bsi",
            rotation_cam_to_world,
            translation_world_to_cam,
        )
        world_points = torch.einsum(
            "bsij,bshwj->bshwi", rotation_cam_to_world, cam_points
        )
        world_points = world_points + translation_cam_to_world[:, :, None, None, :]

        return world_points.reshape(bsz, num_views, height, width, 3)

    def _camera_offsets_to_world(
        self,
        offsets_cam: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> torch.Tensor:
        rotation_world_to_cam = extrinsics[..., :3]
        rotation_cam_to_world = rotation_world_to_cam.transpose(-1, -2)
        return torch.einsum("bsij,bshwj->bshwi", rotation_cam_to_world, offsets_cam)


def build_ava_vggt(**kwargs) -> AvaVGGT:
    return AvaVGGT(**kwargs)
