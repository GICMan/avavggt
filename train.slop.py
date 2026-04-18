import argparse
import __main__
import json
import logging
import math
import sys

from bisect import bisect_right
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as functional

from gsplat import rasterization as gsplat_rasterization
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from build_dataset import Capture, Sample
from model import AvaVGGT, SH_BASES

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

# Dataset shards were written from build_dataset.py when it ran as __main__,
# so numpy pickle loading expects these names to be present on __main__.
__main__.Capture = Capture
__main__.Sample = Sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train AvaVGGT with a multi-view rasterization loss over the dataset "
            "built by build_dataset.py."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("./dataset"),
        help="Root directory containing train/val/test shard subdirectories.",
    )
    parser.add_argument(
        "--train-split",
        type=str,
        default="train",
        help="Dataset split name to use for training.",
    )
    parser.add_argument(
        "--val-split",
        type=str,
        default="val",
        help="Dataset split name to use for validation. If missing, validation is skipped.",
    )
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        default=Path("./models/vggt.pt"),
        help="Optional pretrained VGGT checkpoint for aggregator/camera/depth heads.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./runs/default"),
        help="Directory for checkpoints and training metadata.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from a full training checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--scheduler",
        choices=("none", "cosine"),
        default="none",
        help="Learning-rate scheduler applied per epoch.",
    )
    parser.add_argument(
        "--loss",
        choices=("l1", "ssim"),
        default="l1",
        help="Reconstruction loss used inside the dataset mask.",
    )
    parser.add_argument(
        "--render-size",
        type=int,
        default=128,
        help=(
            "Square render resolution for the supervision loss. The input views "
            "remain at 518x518 for the model."
        ),
    )
    parser.add_argument(
        "--max-render-gaussians",
        type=int,
        default=8192,
        help="Maximum number of predicted Gaussians used during rasterization.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=16,
        help="gsplat tile size. Must be between 2 and 16.",
    )
    parser.add_argument(
        "--radius-clip",
        type=float,
        default=0.0,
        help="Skip Gaussians whose projected radius is <= this many pixels.",
    )
    parser.add_argument(
        "--near-plane",
        type=float,
        default=1e-3,
        help="Near plane used when filtering invalid Gaussian projections.",
    )
    parser.add_argument(
        "--rasterize-mode",
        choices=("classic", "antialiased"),
        default="classic",
        help="gsplat rasterization mode.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Clip global gradient norm to this value. Use <= 0 to disable.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Steps between train log messages.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device: auto, cpu, cuda, cuda:0, ...",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable automatic mixed precision on CUDA.",
    )
    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def maybe_autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


class ShardDataset(Dataset):
    def __init__(self, split_dir: Path):
        self.split_dir = split_dir
        self.shards = sorted(split_dir.glob("*.npy"))
        if not self.shards:
            raise FileNotFoundError(f"No shard files found in {split_dir}")

        self.lengths = []
        self.offsets = [0]
        for shard_path in self.shards:
            shard = np.load(shard_path, allow_pickle=True)
            self.lengths.append(len(shard))
            self.offsets.append(self.offsets[-1] + len(shard))

    def __len__(self) -> int:
        return self.offsets[-1]

    @lru_cache(maxsize=4)
    def _load_shard(self, shard_idx: int):
        return np.load(self.shards[shard_idx], allow_pickle=True)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        if index < 0 or index >= len(self):
            raise IndexError(index)

        shard_idx = bisect_right(self.offsets, index) - 1
        local_idx = index - self.offsets[shard_idx]
        sample = self._to_sample(self._load_shard(shard_idx)[local_idx])

        return {
            "input_imgs": self._image_tensor(sample.input_imgs),
            "input_masks": self._mask_tensor(sample.input_masks),
            "input_c2ws": torch.from_numpy(sample.input_c2ws).to(torch.float32),
            "input_intrin": torch.from_numpy(sample.input_intrin).to(torch.float32),
            "aux_imgs": self._image_tensor(sample.aux_imgs),
            "aux_masks": self._mask_tensor(sample.aux_masks),
            "aux_c2ws": torch.from_numpy(sample.aux_c2ws).to(torch.float32),
            "aux_intrin": torch.from_numpy(sample.aux_intrin).to(torch.float32),
            "capture_folder": sample.source.folder,
            "frame_id": f"{sample.frame_id:06d}",
        }

    @staticmethod
    def _to_sample(entry) -> Sample:
        if isinstance(entry, Sample):
            return entry

        if hasattr(entry, "item"):
            entry = entry.item()

        if not isinstance(entry, Sample):
            raise TypeError(f"Expected Sample, got {type(entry)}")

        return entry

    @staticmethod
    def _image_tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).permute(0, 3, 1, 2).to(torch.float32) / 255.0

    @staticmethod
    def _mask_tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).unsqueeze(1).to(torch.float32) / 255.0


def collate_samples(batch: Iterable[Dict[str, torch.Tensor | str]]):
    batch = list(batch)
    tensor_keys = [
        "input_imgs",
        "input_masks",
        "input_c2ws",
        "input_intrin",
        "aux_imgs",
        "aux_masks",
        "aux_c2ws",
        "aux_intrin",
    ]
    out = {
        key: torch.stack([sample[key] for sample in batch], dim=0)
        for key in tensor_keys
    }
    out["capture_folder"] = [sample["capture_folder"] for sample in batch]
    out["frame_id"] = [sample["frame_id"] for sample in batch]
    return out


def resize_supervision_views(
    images: torch.Tensor,
    masks: torch.Tensor,
    intrinsics: torch.Tensor,
    render_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, _, height, width = images.shape
    if height == render_size and width == render_size:
        return images, masks, intrinsics

    flat_images = images.reshape(-1, 3, height, width)
    flat_masks = masks.reshape(-1, 1, height, width)

    resized_images = functional.interpolate(
        flat_images,
        size=(render_size, render_size),
        mode="bilinear",
        align_corners=False,
    )
    resized_masks = functional.interpolate(
        flat_masks,
        size=(render_size, render_size),
        mode="nearest",
    )

    scale_x = render_size / width
    scale_y = render_size / height
    scaled_intrinsics = intrinsics.clone()
    scaled_intrinsics[..., 0, 0] *= scale_x
    scaled_intrinsics[..., 1, 1] *= scale_y
    scaled_intrinsics[..., 0, 2] *= scale_x
    scaled_intrinsics[..., 1, 2] *= scale_y

    new_shape = (*images.shape[:2], 3, render_size, render_size)
    mask_shape = (*masks.shape[:2], 1, render_size, render_size)
    return (
        resized_images.reshape(new_shape),
        resized_masks.reshape(mask_shape),
        scaled_intrinsics,
    )


def c2w_to_w2c(c2w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    c2w_rot = c2w[..., :3, :3]
    c2w_transl = c2w[..., :3, 3]
    w2c_rot = c2w_rot.transpose(-1, -2)
    w2c_transl = (-w2c_rot @ c2w_transl.unsqueeze(-1)).squeeze(-1)
    return w2c_rot, w2c_transl


def c2w_to_viewmats(c2w: torch.Tensor) -> torch.Tensor:
    w2c_rot, w2c_transl = c2w_to_w2c(c2w)
    viewmats = torch.eye(4, device=c2w.device, dtype=c2w.dtype).repeat(
        c2w.shape[0], 1, 1
    )
    viewmats[:, :3, :3] = w2c_rot
    viewmats[:, :3, 3] = w2c_transl
    return viewmats


def xyzw_to_wxyz(quaternions: torch.Tensor) -> torch.Tensor:
    return torch.cat([quaternions[..., 3:4], quaternions[..., :3]], dim=-1)


def ssim_map(
    rendered: torch.Tensor,
    target: torch.Tensor,
    window: torch.Tensor,
) -> torch.Tensor:
    c1 = 0.01**2
    c2 = 0.03**2
    padding = window.shape[-1] // 2

    mu_x = functional.conv2d(rendered, window, padding=padding, groups=3)
    mu_y = functional.conv2d(target, window, padding=padding, groups=3)

    mu_x_sq = mu_x.square()
    mu_y_sq = mu_y.square()
    mu_xy = mu_x * mu_y

    sigma_x_sq = (
        functional.conv2d(rendered * rendered, window, padding=padding, groups=3)
        - mu_x_sq
    )
    sigma_y_sq = (
        functional.conv2d(target * target, window, padding=padding, groups=3) - mu_y_sq
    )
    sigma_xy = (
        functional.conv2d(rendered * target, window, padding=padding, groups=3) - mu_xy
    )

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    score = numerator / denominator.clamp_min(1e-6)
    return score.mean(dim=1, keepdim=True)


class GSplatRenderer(nn.Module):
    def __init__(
        self,
        image_size: int,
        near_plane: float,
        radius_clip: float,
        tile_size: int,
        rasterize_mode: str,
    ):
        super().__init__()
        self.image_size = image_size
        self.near_plane = near_plane
        self.radius_clip = radius_clip
        self.tile_size = tile_size
        self.rasterize_mode = rasterize_mode

    def forward(
        self,
        means: torch.Tensor,
        rotations: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        sh_coeffs: torch.Tensor,
        c2ws: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> torch.Tensor:
        if means.device.type != "cuda":
            raise RuntimeError("gsplat rasterization requires CUDA tensors.")

        viewmats = c2w_to_viewmats(c2ws)
        quats = xyzw_to_wxyz(rotations)
        colors = sh_coeffs.reshape(-1, SH_BASES, 3)
        backgrounds = torch.zeros(
            (c2ws.shape[0], 3),
            device=means.device,
            dtype=means.dtype,
        )

        renders, _, _ = gsplat_rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=intrinsics,
            width=self.image_size,
            height=self.image_size,
            near_plane=self.near_plane,
            radius_clip=self.radius_clip,
            sh_degree=2,
            packed=True,
            tile_size=self.tile_size,
            backgrounds=backgrounds,
            render_mode="RGB",
            rasterize_mode=self.rasterize_mode,
        )
        return renders.permute(0, 3, 1, 2).contiguous()


def masked_l1_loss(
    rendered: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    weight = mask.expand_as(rendered)
    denom = weight.sum().clamp_min(1.0)
    return (torch.abs(rendered - target) * weight).sum() / denom


def masked_ssim_loss(
    rendered: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    window: torch.Tensor,
) -> torch.Tensor:
    score = ssim_map(rendered.unsqueeze(0), target.unsqueeze(0), window)[0]
    denom = mask.sum().clamp_min(1.0)
    return ((1.0 - score) * mask).sum() / denom


def multiview_reconstruction_loss(
    model_outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    renderer: GSplatRenderer,
    loss_name: str,
    render_size: int,
    max_render_gaussians: int,
    ssim_window: torch.Tensor | None,
) -> torch.Tensor:
    input_imgs = batch["input_imgs"]
    input_masks = batch["input_masks"]
    input_c2ws = batch["input_c2ws"]
    input_intrin = batch["input_intrin"]
    aux_imgs = batch["aux_imgs"]
    aux_masks = batch["aux_masks"]
    aux_c2ws = batch["aux_c2ws"]
    aux_intrin = batch["aux_intrin"]

    supervision_imgs = torch.cat([input_imgs, aux_imgs], dim=1)
    supervision_masks = torch.cat([input_masks, aux_masks], dim=1)
    supervision_c2ws = torch.cat([input_c2ws, aux_c2ws], dim=1)
    supervision_intrin = torch.cat([input_intrin, aux_intrin], dim=1)

    supervision_imgs, supervision_masks, supervision_intrin = resize_supervision_views(
        supervision_imgs,
        supervision_masks,
        supervision_intrin,
        render_size=render_size,
    )

    means = model_outputs["means"]
    rotations = model_outputs["rotations"]
    scales = model_outputs["scales"]
    opacities = model_outputs["opacities"]
    sh_coeffs = model_outputs["sh_coeffs"]

    if max_render_gaussians > 0:
        means = means[:, :max_render_gaussians]
        rotations = rotations[:, :max_render_gaussians]
        scales = scales[:, :max_render_gaussians]
        opacities = opacities[:, :max_render_gaussians]
        sh_coeffs = sh_coeffs[:, :max_render_gaussians]

    sample_losses = []
    for batch_idx in range(supervision_imgs.shape[0]):
        rendered_views = renderer(
            means=means[batch_idx],
            rotations=rotations[batch_idx],
            scales=scales[batch_idx],
            opacities=opacities[batch_idx, :, 0],
            sh_coeffs=sh_coeffs[batch_idx],
            c2ws=supervision_c2ws[batch_idx],
            intrinsics=supervision_intrin[batch_idx],
        )

        view_losses = []
        for view_idx in range(rendered_views.shape[0]):
            if loss_name == "l1":
                view_loss = masked_l1_loss(
                    rendered=rendered_views[view_idx],
                    target=supervision_imgs[batch_idx, view_idx],
                    mask=supervision_masks[batch_idx, view_idx],
                )
            else:
                view_loss = masked_ssim_loss(
                    rendered=rendered_views[view_idx],
                    target=supervision_imgs[batch_idx, view_idx],
                    mask=supervision_masks[batch_idx, view_idx],
                    window=ssim_window,
                )
            view_losses.append(view_loss)

        sample_losses.append(torch.stack(view_losses).mean())

    return torch.stack(sample_losses).mean()


def make_ssim_window(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    kernel_size = 11
    sigma = 1.5
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    gauss = torch.exp(-(coords.square()) / (2.0 * sigma**2))
    gauss = gauss / gauss.sum()
    window_2d = gauss[:, None] * gauss[None, :]
    return window_2d.expand(3, 1, kernel_size, kernel_size).contiguous()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    step: int,
    best_val_loss: float,
    args: argparse.Namespace,
):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "epoch": epoch,
        "step": step,
        "best_val_loss": best_val_loss,
        "args": vars(args),
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
) -> Tuple[int, int, float]:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint["scheduler"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint["epoch"], checkpoint["step"], checkpoint["best_val_loss"]


def run_epoch(
    model: AvaVGGT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scheduler,
    scaler: torch.cuda.amp.GradScaler | None,
    renderer: GSplatRenderer,
    loss_name: str,
    render_size: int,
    max_render_gaussians: int,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
    log_every: int,
    epoch_idx: int,
    split_name: str,
) -> float:
    training = optimizer is not None
    model.train(training)

    ssim_window = (
        make_ssim_window(device, torch.float32) if loss_name == "ssim" else None
    )
    total_loss = 0.0
    step_count = 0

    pbar = tqdm(loader, desc=f"{split_name} {epoch_idx:03d}", leave=False)
    for step_idx, batch in enumerate(pbar, start=1):
        batch = {
            key: (
                value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            )
            for key, value in batch.items()
        }

        if training:
            optimizer.zero_grad(set_to_none=True)

        context = maybe_autocast(device, use_amp)
        with torch.set_grad_enabled(training):
            with context:
                model_outputs = model(batch["input_imgs"])

            model_outputs = {
                key: value.to(torch.float32)
                for key, value in model_outputs.items()
                if torch.is_tensor(value)
            }

            loss = multiview_reconstruction_loss(
                model_outputs=model_outputs,
                batch=batch,
                renderer=renderer,
                loss_name=loss_name,
                render_size=render_size,
                max_render_gaussians=max_render_gaussians,
                ssim_window=ssim_window,
            )

        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        total_loss += loss.detach().item()
        step_count += 1
        avg_loss = total_loss / step_count
        pbar.set_postfix(loss=f"{avg_loss:.4f}")

        if training and step_idx % log_every == 0:
            logger.info(
                "%s epoch=%d step=%d loss=%.6f",
                split_name,
                epoch_idx,
                step_idx,
                avg_loss,
            )

    if training and scheduler is not None:
        scheduler.step()

    return total_loss / max(step_count, 1)


def main():
    args = parse_args()
    device = get_device(args.device)
    use_amp = args.amp and device.type == "cuda"

    if args.epochs > 0 and device.type != "cuda":
        raise RuntimeError("gsplat-backed training requires a CUDA device.")

    torch.set_float32_matmul_precision("high")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "train_args.json", "w") as f:
        json.dump(vars(args), f, indent=2, default=str)

    train_dataset = ShardDataset(args.dataset_root / args.train_split)
    val_split_dir = args.dataset_root / args.val_split
    val_dataset = None
    if val_split_dir.exists() and any(val_split_dir.glob("*.npy")):
        val_dataset = ShardDataset(val_split_dir)
    else:
        logger.warning(
            "validation split %s not found; skipping validation", val_split_dir
        )

    logger.info("train samples: %d", len(train_dataset))
    if val_dataset is not None:
        logger.info("val samples: %d", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_samples,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
            collate_fn=collate_samples,
        )

    model = AvaVGGT().to(device)
    if args.backbone_checkpoint.exists():
        logger.info("loading backbone weights from %s", args.backbone_checkpoint)
        model.load_backbone(args.backbone_checkpoint, device)
    else:
        logger.warning(
            "backbone checkpoint %s not found; training from current initialization",
            args.backbone_checkpoint,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(args.epochs, 1),
        )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    renderer = GSplatRenderer(
        image_size=args.render_size,
        near_plane=args.near_plane,
        radius_clip=args.radius_clip,
        tile_size=args.tile_size,
        rasterize_mode=args.rasterize_mode,
    ).to(device)

    start_epoch = 0
    global_step = 0
    best_val_loss = math.inf

    if args.resume is not None:
        logger.info("resuming from %s", args.resume)
        start_epoch, global_step, best_val_loss = load_checkpoint(
            path=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        start_epoch += 1

    for epoch_idx in range(start_epoch, args.epochs):
        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            renderer=renderer,
            loss_name=args.loss,
            render_size=args.render_size,
            max_render_gaussians=args.max_render_gaussians,
            device=device,
            use_amp=use_amp,
            grad_clip=args.grad_clip,
            log_every=args.log_every,
            epoch_idx=epoch_idx,
            split_name="train",
        )

        val_loss = None
        if val_loader is not None:
            with torch.no_grad():
                val_loss = run_epoch(
                    model=model,
                    loader=val_loader,
                    optimizer=None,
                    scheduler=None,
                    scaler=None,
                    renderer=renderer,
                    loss_name=args.loss,
                    render_size=args.render_size,
                    max_render_gaussians=args.max_render_gaussians,
                    device=device,
                    use_amp=False,
                    grad_clip=0.0,
                    log_every=args.log_every,
                    epoch_idx=epoch_idx,
                    split_name="val",
                )

        metric_for_best = train_loss if val_loss is None else val_loss
        global_step += len(train_loader)
        if val_loss is None:
            logger.info(
                "epoch=%d train_loss=%.6f lr=%.6e",
                epoch_idx,
                train_loss,
                optimizer.param_groups[0]["lr"],
            )
        else:
            logger.info(
                "epoch=%d train_loss=%.6f val_loss=%.6f lr=%.6e",
                epoch_idx,
                train_loss,
                val_loss,
                optimizer.param_groups[0]["lr"],
            )

        latest_path = args.output_dir / "latest.pt"
        save_checkpoint(
            path=latest_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch_idx,
            step=global_step,
            best_val_loss=min(best_val_loss, metric_for_best),
            args=args,
        )

        if metric_for_best < best_val_loss:
            best_val_loss = metric_for_best
            save_checkpoint(
                path=args.output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch_idx,
                step=global_step,
                best_val_loss=best_val_loss,
                args=args,
            )


if __name__ == "__main__":
    main()
