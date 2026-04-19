import logging
import sys
import os

from dataloader import SampleBatch
from pathlib import Path

import wandb

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torch.distributed as distributed

from tqdm import trange, tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import gsplat.rendering as rendering
from fused_ssim import fused_ssim

from dataloader import AvaDataset
from model import AvaVGGT
from build_dataset import Sample, Capture

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)

IMG_SIZE = 518

TRAIN_PATH = "./dataset/train"
VAL_PATH = "./dataset/val"

BACKBONE_PATH = "./models/vggt.pt"

CHECKPOINT_PATH = "./checkpoints"

BATCH_SIZE = 1

CONFIG = {
    "lr": 1e-4,
    "weight_decay": 1e-2,
    "epochs": 100,
    "ssim_epoch": 0,
    "l_rgb": 0.75,
    "l_ssim": 0.30,
    "l_alpha": 0.25,
    "l_gate": 0.045,
}


def step(model: AvaVGGT, batch: SampleBatch, dev_a, dev_b, ssim=False, hist=False):
    batch_size, num_in_views, _, _, _ = batch.input_imgs.shape
    _, num_aux_views, _, _, _ = batch.aux_imgs.shape

    out = model(batch.input_imgs.to(dev_a))

    extrinsics = torch.eye(4, device=dev_b).repeat(
        batch_size, num_in_views + num_aux_views, 1, 1
    )
    extrinsics[..., :3, :] = torch.cat(
        [out["extrinsics"], batch.aux_w2cs.to(dev_b)], dim=1
    )

    intrinsics = torch.cat([out["intrinsics"], batch.aux_intrin.to(dev_b)], dim=1)

    (
        render_colors,
        render_alphas,
        _,
    ) = rendering.rasterization(
        means=out["means"],
        quats=out["rotations"],
        scales=out["scales"],
        opacities=out["opacities"].squeeze(-1),
        colors=out["sh_coeffs"].view(batch_size, -1, 9, 3),
        viewmats=extrinsics,
        Ks=intrinsics,
        width=IMG_SIZE,
        height=IMG_SIZE,
        sh_degree=2,
        packed=False,
        render_mode="RGB",
    )

    render_colors = render_colors.permute(0, 1, 4, 2, 3)
    render_alphas = render_alphas.permute(0, 1, 4, 2, 3)

    rgb_truth = torch.cat([batch.input_imgs.to(dev_b), batch.aux_imgs.to(dev_b)], dim=1)

    mask_truth = torch.cat(
        [batch.input_masks.to(dev_b), batch.aux_masks.to(dev_b)], dim=1
    )

    masked_rgb = rgb_truth * mask_truth

    loss = nn.L1Loss()
    rgb_loss = loss(render_colors, masked_rgb)
    alpha_loss = loss(render_alphas, mask_truth)

    gs_count = torch.count_nonzero(out["opacities"] > 0.05)

    if ssim:
        # fused_ssim outputs a SSIM score which is [0, 1] where
        # 0 is not similar at all and 1 is exactly the same.
        ssim_loss = 1.0 - fused_ssim(render_colors, masked_rgb)
    else:
        ssim_loss = None

    if hist:
        gate_hist = wandb.Histogram(out["gate"].detach().reshape(-1).cpu())
        op_hist = wandb.Histogram(out["opacities"].detach().reshape(-1).cpu())
    else:
        gate_hist = None
        op_hist = None

    gate_loss = (out["gate"] * (1.0 - out["gate"])).mean()

    return (
        rgb_loss,
        alpha_loss,
        ssim_loss,
        gate_loss,
        gs_count,
        gate_hist,
        op_hist,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Cuda is required for rendering splats")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed.init_process_group(backend="nccl")

    if local_rank == 0:
        run = wandb.init(project="AvaVGGT", config=CONFIG)
        config = run.config
        logger.info(f"Run ID: {run.id}")
    else:
        config = CONFIG

    dev_a = torch.device("cuda", local_rank * 2)
    dev_b = torch.device("cuda", local_rank * 2 + 1)

    train_dataset = AvaDataset(Path(TRAIN_PATH))
    train_sampler = data.distributed.DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=local_rank,
        shuffle=True,
    )

    train_loader: data.DataLoader[SampleBatch] = data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=dev_a,
        persistent_workers=True,
        collate_fn=SampleBatch.collate,
    )

    val_dataset = AvaDataset(Path(VAL_PATH))
    val_sampler = data.distributed.DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=local_rank,
        shuffle=False,
    )
    val_loader: data.DataLoader[SampleBatch] = data.DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        sampler=val_sampler,
        num_workers=4,
        pin_memory=dev_a,
        persistent_workers=True,
        collate_fn=SampleBatch.collate,
    )

    checkpoint_dir = Path(CHECKPOINT_PATH)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model = AvaVGGT(dev_a, dev_b)
    model.load_backbone(BACKBONE_PATH)

    model_ddp = nn.parallel.DistributedDataParallel(model)

    optimizer = optim.AdamW(
        (p for p in model_ddp.parameters() if p.requires_grad),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["epochs"],
    )

    if local_rank == 0:
        run.watch(model_ddp, log_freq=100)

    curr_step = 0
    for epoch in trange(config["epochs"], disable=(local_rank != 0)):
        train_sampler.set_epoch(epoch)

        model.train()

        epoch_loss = torch.tensor(0, device=dev_b, dtype=torch.float32)
        num_batches = torch.tensor(0, device=dev_b, dtype=torch.float32)

        pbar = tqdm(train_loader, disable=(local_rank != 0))
        for batch_index, batch in enumerate(pbar):
            optimizer.zero_grad(set_to_none=True)

            rgb_loss, alpha_loss, ssim_loss, gate_loss, gs_count, gate_hist, op_hist = (
                step(
                    model_ddp,
                    batch,
                    dev_a,
                    dev_b,
                    ssim=(epoch >= config["ssim_epoch"]),
                    hist=(local_rank == 0 and curr_step % 25 == 0),
                )
            )

            loss = (
                config["l_rgb"] * rgb_loss
                + (config["l_ssim"] * ssim_loss if ssim_loss is not None else 0)
                + config["l_alpha"] * alpha_loss
                + config["l_gate"] * gate_loss
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

            if local_rank == 0 and curr_step % 25 == 0:
                run.log(
                    {
                        "epoch": epoch,
                        "gs-count": gs_count.item(),
                        "gate-hist": gate_hist,
                        "opacity-hist": op_hist,
                        "step-loss": loss.item(),
                        "rgb-loss": rgb_loss.item(),
                        "ssim-loss": ssim_loss.item() if ssim_loss is not None else 0,
                        "alpha-loss": alpha_loss.item(),
                        "gate-loss": gate_loss.item(),
                    },
                    step=curr_step,
                )
                pbar.set_description(f"Loss: {loss.item()}")

            curr_step += 1

        distributed.all_reduce(epoch_loss, op=distributed.ReduceOp.SUM)
        distributed.all_reduce(num_batches, op=distributed.ReduceOp.SUM)

        scheduler.step()

        with torch.no_grad():
            model.eval()
            val_loss = torch.tensor(0, device=dev_b, dtype=torch.float32)
            num_val_batches = torch.tensor(0, device=dev_b, dtype=torch.float32)

            for batch in val_loader:
                rgb_loss, alpha_loss, ssim_loss, gate_loss, gs_count, _, _ = step(
                    model_ddp,
                    batch,
                    dev_a,
                    dev_b,
                    ssim=(epoch >= config["ssim_epoch"]),
                )
                loss = (
                    config["l_rgb"] * rgb_loss
                    + (config["l_ssim"] * ssim_loss if ssim_loss is not None else 0)
                    + config["l_alpha"] * alpha_loss
                    + config["l_gate"] * gate_loss
                )

                val_loss += loss
                num_val_batches += 1

            distributed.all_reduce(val_loss, op=distributed.ReduceOp.SUM)
            distributed.all_reduce(num_val_batches, op=distributed.ReduceOp.SUM)

        if local_rank == 0:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "wandb_run_id": run.id,
            }
            run.log(
                {
                    "epoch": epoch,
                    "epoch-loss": (epoch_loss / num_batches).item(),
                    "val-loss": (val_loss / num_val_batches).item(),
                },
                step=curr_step,
            )
            torch.save(checkpoint, checkpoint_dir / "checkpoint_last.pt")

        if local_rank == 0 and epoch % 8 == 0:
            torch.save(checkpoint, checkpoint_dir / f"checkpoint{epoch:03d}.pt")

    distributed.destroy_process_group()


if __name__ == "__main__":
    with logging_redirect_tqdm():
        main()
