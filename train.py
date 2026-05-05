import os

from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as distributed
import torch.optim as optim
import torch.utils.data as data

import gsplat.rendering as rendering
from tqdm import trange, tqdm
import wandb

from dataloader import AvaDataset, SampleBatch
from model import AvaVGGT, AvaOut
from build_dataset import Sample, Capture

from fused_ssim import fused_ssim

CONFIG = {
    "lr": 1e-4,
    "weight_decay": 1e-2,
    "epochs": 50,
    "l_rgb": 0.70,
    "l_ssim": 0.30,
    "l_alpha": 0.10,
}

RENDER_SIZE = 518


def step(model: AvaVGGT, batch: SampleBatch, config, run, curr_step, device):
    batch_size, num_in_views, _, _, _ = batch.input_imgs.shape
    _, num_aux_views, _, _, _ = batch.aux_imgs.shape

    out: AvaOut = model(
        batch.input_imgs.to(device),
        torch.cat([batch.input_w2cs, batch.aux_w2cs], dim=1).to(device),
        torch.cat([batch.input_intrin, batch.aux_intrin], dim=1).to(device),
    )

    extrinsics = torch.eye(4, device=device).repeat(
        batch_size, num_in_views + num_aux_views, 1, 1
    )

    extrinsics[..., :3, :] = out.extrinsics
    (
        render_colors,
        render_alphas,
        _,
    ) = rendering.rasterization(
        means=out.means,
        quats=out.rotations,
        scales=out.scales,
        opacities=out.opacities.squeeze(-1),
        colors=out.sh_coeffs.view(batch_size, -1, 9, 3),
        viewmats=extrinsics,
        Ks=out.intrinsics,
        width=RENDER_SIZE,
        height=RENDER_SIZE,
        sh_degree=2,
        packed=False,
        render_mode="RGB",
    )

    render_colors = render_colors.permute(0, 1, 4, 2, 3)
    render_alphas = render_alphas.permute(0, 1, 4, 2, 3)

    rgb_truth = torch.cat(
        [batch.input_imgs.to(device), batch.aux_imgs.to(device)], dim=1
    )

    mask_truth = torch.cat(
        [batch.input_masks.to(device), batch.aux_masks.to(device)], dim=1
    )

    masked_rgb = rgb_truth * mask_truth
    loss = nn.L1Loss()
    rgb_loss = loss(render_colors, masked_rgb)
    alpha_loss = loss(render_alphas, mask_truth)

    gs_count = torch.count_nonzero(out.opacities > 0.05).detach()

    # fused_ssim expects 2D images in [N, C, H, W]. Flatten the view axis
    # into the batch axis and clamp to the documented [0, 1] range.
    flat_render_colors = render_colors.flatten(0, 1).clamp(0.0, 1.0)
    flat_masked_rgb = masked_rgb.flatten(0, 1).clamp(0.0, 1.0)
    ssim_loss = 1.0 - fused_ssim(flat_render_colors, flat_masked_rgb)

    loss_total = (
        config["l_rgb"] * rgb_loss
        + config["l_alpha"] * alpha_loss
        + config["l_ssim"] * ssim_loss
    )

    renders = []
    for rgb in render_colors[0]:
        renders.append(wandb.Image(rgb.cpu()))

    if run is not None and curr_step % 50 == 0:
        run.log(
            {
                "batch_loss": loss_total,
                "rgb_loss": rgb_loss,
                "alpha_loss": alpha_loss,
                "ssim_loss": ssim_loss,
                "gs_count": gs_count,
                "scale_hist": wandb.Histogram(out.scales.detach().reshape(-1).cpu()),
                "op_hist": wandb.Histogram(out.opacities.detach().reshape(-1).cpu()),
                "batch_renders": renders,
            },
            step=curr_step,
        )

    return loss_total


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Cuda is required for rendering splats")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed.init_process_group(backend="nccl")

    if local_rank == 0:
        run = wandb.init(project="AvaVGGT", config=CONFIG)
        config = run.config
    else:
        run = None
        config = CONFIG

    device = torch.device("cuda", local_rank)
    train_dataset = AvaDataset(Path("./dataset/train"))
    train_sampler = data.distributed.DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=local_rank,
        shuffle=True,
    )
    train_loader: data.DataLoader[SampleBatch] = data.DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=device,
        persistent_workers=True,
        collate_fn=SampleBatch.collate,
    )

    val_dataset = AvaDataset(Path("./dataset/val"))
    val_sampler = data.distributed.DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=local_rank,
        shuffle=False,
    )
    val_loader: data.DataLoader[SampleBatch] = data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        sampler=val_sampler,
        num_workers=4,
        pin_memory=device,
        persistent_workers=True,
        collate_fn=SampleBatch.collate,
    )

    checkpoint_dir = Path("./checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model = AvaVGGT()
    model.load_backbone("./models/vggt.pt")
    model.to(device)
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
        model_ddp.train()

        train_sampler.set_epoch(epoch)
        train_loss = torch.tensor(0, device=device, dtype=torch.float32)
        num_batches = torch.tensor(0, device=device, dtype=torch.float32)

        pbar = tqdm(train_loader, disable=(local_rank != 0))
        for batch_index, batch in enumerate(pbar):
            optimizer.zero_grad(set_to_none=True)

            loss = step(model_ddp, batch, config, run, curr_step, device)
            loss.backward()
            optimizer.step()

            train_loss += loss
            num_batches += 1
            curr_step += 1

        scheduler.step()

        distributed.all_reduce(train_loss, op=distributed.ReduceOp.SUM)
        distributed.all_reduce(num_batches, op=distributed.ReduceOp.SUM)

        with torch.no_grad():
            model_ddp.eval()

            val_loss = torch.tensor(0, device=device, dtype=torch.float32)
            num_val_batches = torch.tensor(0, device=device, dtype=torch.float32)

            for batch in val_loader:
                val_loss += step(model_ddp, batch, config, None, 0, device)
                num_val_batches += 1

            distributed.all_reduce(val_loss, op=distributed.ReduceOp.SUM)
            distributed.all_reduce(num_val_batches, op=distributed.ReduceOp.SUM)

            if local_rank == 0:
                run.log(
                    {
                        "epoch": epoch,
                        "val_loss": val_loss / num_val_batches,
                        "train_loss": train_loss / num_batches,
                    },
                    step=curr_step,
                )
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "wandb_run_id": run.id,
                }
                torch.save(checkpoint, checkpoint_dir / "checkpoint_last.pt")

            if local_rank == 0 and epoch % 5 == 0:
                torch.save(checkpoint, checkpoint_dir / f"checkpoint{epoch:03d}.pt")

    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
