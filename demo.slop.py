from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import viser
import viser.transforms as vtf

from model import build_ava_vggt


@dataclass
class DemoSample:
    input_cam_ids: list[str]
    input_imgs: np.ndarray
    input_masks: np.ndarray
    input_c2ws: np.ndarray
    input_intrin: np.ndarray
    aux_cam_ids: list[str] | None = None
    aux_imgs: np.ndarray | None = None
    aux_masks: np.ndarray | None = None
    aux_c2ws: np.ndarray | None = None
    aux_intrin: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run feed-forward Gaussian inference on one dataset sample and view it in viser."
    )
    parser.add_argument(
        "--sample",
        type=Path,
        required=True,
        help="Path to a saved sample .npy file or a dataset shard .npy file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a checkpoint containing model weights.",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Index to use when --sample points at a shard file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device to run inference on.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host interface for the viser server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8081,
        help="Port for the viser server.",
    )
    parser.add_argument(
        "--max-gaussians",
        type=int,
        default=150_000,
        help="Cap the number of displayed gaussians after confidence sorting.",
    )
    parser.add_argument(
        "--confidence-quantile",
        type=float,
        default=0.8,
        help="Keep gaussians at or above this confidence quantile before max-gaussians capping.",
    )
    parser.add_argument(
        "--render-scale",
        type=float,
        default=0.01,
        help="Global world scale in the viser scene.",
    )
    return parser.parse_args()


def _coerce_sample(sample_obj: object) -> DemoSample:
    if isinstance(sample_obj, np.ndarray) and sample_obj.dtype == object:
        if sample_obj.shape == ():
            sample_obj = sample_obj.item()
        elif sample_obj.size == 1:
            sample_obj = sample_obj.reshape(()).item()

    if isinstance(sample_obj, DemoSample):
        return sample_obj

    if hasattr(sample_obj, "__dict__"):
        fields = sample_obj.__dict__
        return DemoSample(**fields)

    raise TypeError(f"Unsupported sample type: {type(sample_obj)!r}")


def load_sample(path: Path, sample_index: int) -> DemoSample:
    loaded = np.load(path, allow_pickle=True)

    if isinstance(loaded, np.ndarray) and loaded.dtype == object and loaded.shape == ():
        return _coerce_sample(loaded.item())

    if isinstance(loaded, np.ndarray) and loaded.dtype == object:
        if sample_index >= len(loaded):
            raise IndexError(f"sample-index {sample_index} out of range for {path}")
        return _coerce_sample(loaded[sample_index])

    raise ValueError(
        f"Expected an object array in {path}, got dtype={loaded.dtype}, shape={loaded.shape}"
    )


def load_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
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


def prepare_images(sample: DemoSample, device: torch.device) -> torch.Tensor:
    images = np.asarray(sample.input_imgs, dtype=np.float32) / 255.0
    masks = (np.asarray(sample.input_masks) > 0).astype(np.float32)[..., None]
    images = images * masks
    images = torch.from_numpy(images).permute(0, 3, 1, 2).unsqueeze(0)
    return images.to(device=device)


def quaternion_wxyz_to_rotation_matrix(quaternions: np.ndarray) -> np.ndarray:
    quaternions = np.asarray(quaternions, dtype=np.float32)
    quaternions = quaternions / np.linalg.norm(
        quaternions, axis=-1, keepdims=True
    ).clip(min=1e-8)
    w, x, y, z = np.moveaxis(quaternions, -1, 0)

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.stack(
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ],
        axis=-1,
    ).reshape(quaternions.shape[:-1] + (3, 3))


def build_covariances(scales: np.ndarray, rotations_wxyz: np.ndarray) -> np.ndarray:
    rotations = quaternion_wxyz_to_rotation_matrix(rotations_wxyz)
    diagonal = np.zeros(scales.shape[:-1] + (3, 3), dtype=np.float32)
    diagonal[..., 0, 0] = scales[..., 0] ** 2
    diagonal[..., 1, 1] = scales[..., 1] ** 2
    diagonal[..., 2, 2] = scales[..., 2] ** 2
    return rotations @ diagonal @ np.swapaxes(rotations, -1, -2)


def sh_to_rgb(sh_coeffs: np.ndarray) -> np.ndarray:
    coeffs = np.asarray(sh_coeffs, dtype=np.float32)
    dc = coeffs[:, :3]
    rgb = 0.2820948 * dc + 0.5
    return np.clip(rgb, 0.0, 1.0)


def select_visible_gaussians(
    outputs: dict[str, torch.Tensor],
    confidence_quantile: float,
    max_gaussians: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    means = outputs["flat_means"][0].detach().cpu().numpy()
    rotations = outputs["flat_rotations"][0].detach().cpu().numpy()
    scales = outputs["flat_scales"][0].detach().cpu().numpy()
    opacity = outputs["flat_opacity"][0].detach().cpu().numpy()
    sh_coeffs = outputs["flat_sh_coeffs"][0].detach().cpu().numpy()
    mask = outputs["flat_mask"][0].detach().cpu().numpy().astype(bool)
    confidence = outputs["flat_confidence"][0].detach().cpu().numpy()

    means = means[mask]
    rotations = rotations[mask]
    scales = scales[mask]
    opacity = opacity[mask]
    sh_coeffs = sh_coeffs[mask]
    confidence = confidence[mask]

    if len(confidence) == 0:
        raise ValueError("Model produced zero valid gaussians after masking.")

    threshold = np.quantile(confidence, np.clip(confidence_quantile, 0.0, 1.0))
    keep = confidence >= threshold
    means = means[keep]
    rotations = rotations[keep]
    scales = scales[keep]
    opacity = opacity[keep]
    sh_coeffs = sh_coeffs[keep]
    confidence = confidence[keep]

    order = np.argsort(confidence)[::-1]
    if max_gaussians > 0:
        order = order[:max_gaussians]

    means = means[order].astype(np.float32)
    covariances = build_covariances(
        scales[order].astype(np.float32), rotations[order].astype(np.float32)
    )
    rgbs = sh_to_rgb(sh_coeffs[order]).astype(np.float32)
    opacities = opacity[order].astype(np.float32)
    return means, covariances, rgbs, opacities


def add_camera_frustums(
    server: viser.ViserServer,
    sample: DemoSample,
    render_scale: float,
) -> None:
    for cam_id, c2w, intrinsics in zip(
        sample.input_cam_ids, sample.input_c2ws, sample.input_intrin, strict=True
    ):
        c2w = np.asarray(c2w, dtype=np.float32)
        intrinsics = np.asarray(intrinsics, dtype=np.float32)
        width = 2.0 * intrinsics[0, 2]
        height = 2.0 * intrinsics[1, 2]
        fy = intrinsics[1, 1]

        server.scene.add_camera_frustum(
            f"/inputs/{cam_id}",
            position=c2w[:3, 3] * render_scale,
            wxyz=vtf.SO3.from_matrix(c2w[:3, :3]).wxyz,
            fov=2.0 * np.arctan(height / (2.0 * fy)),
            aspect=float(width / height),
            scale=0.12,
            color=(255, 128, 0),
        )
        server.scene.add_label(
            f"/inputs/{cam_id}/label",
            text=str(cam_id),
            position=c2w[:3, 3] * render_scale,
        )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    sample = load_sample(args.sample, args.sample_index)

    model = build_ava_vggt(num_views=len(sample.input_cam_ids))
    state_dict = load_state_dict(args.checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Missing checkpoint keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected checkpoint keys: {len(unexpected)}")

    model.to(device)
    model.eval()

    images = prepare_images(sample, device)

    with torch.inference_mode():
        outputs = model(images)

    means, covariances, rgbs, opacities = select_visible_gaussians(
        outputs,
        confidence_quantile=args.confidence_quantile,
        max_gaussians=args.max_gaussians,
    )

    server = viser.ViserServer(host=args.host, port=args.port)
    server.scene.world_axes.visible = True

    add_camera_frustums(server, sample, args.render_scale)
    server.scene.add_gaussian_splats(
        "/predicted_splats",
        centers=means * args.render_scale,
        covariances=covariances * (args.render_scale**2),
        rgbs=rgbs,
        opacities=opacities,
    )

    gui = server.gui
    gui.add_markdown(
        "\n".join(
            [
                f"**Sample:** `{args.sample}`",
                f"**Checkpoint:** `{args.checkpoint}`",
                f"**Gaussians:** `{len(means):,}`",
            ]
        )
    )

    print(f"Viewer running at http://{args.host}:{args.port}")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
