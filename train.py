import logging
import sys
import os

from dataloader import SampleBatch
from pathlib import Path
from dataclasses import dataclass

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
    "epochs": 30,
    "l_in": 0.30,
    "l_aux": 0.40,
    "l_ssim": 0.30,
    "l_alpha": 0.10,
}


@dataclass
class Losses:
    in_loss: torch.Tensor
    aux_loss: torch.Tensor
    alpha_loss: torch.Tensor
    ssim_loss: torch.Tensor

    def calc(self, config):
        return (
            self.in_loss * config["l_in"]
            + self.aux_loss * config["l_aux"]
            + self.ssim_loss * config["l_ssim"]
            + self.alpha_loss * config["l_alpha"]
        )


def step(model: AvaVGGT, batch: SampleBatch, dev_a, dev_b, hist=False):
    batch_size, num_in_views, _, _, _ = batch.input_imgs.shape
    _, num_aux_views, _, _, _ = batch.aux_imgs.shape

    out = model(batch.input_imgs.to(dev_a))

    extrinsics = torch.eye(4, device=dev_b).repeat(
        batch_size, num_in_views + num_aux_views, 1, 1
    )
    # extrinsics[..., :3, :] = torch.cat(
    #     [out["extrinsics"], batch.aux_w2cs.to(dev_b)], dim=1
    # )
    #
    # intrinsics = torch.cat([out["intrinsics"], batch.aux_intrin.to(dev_b)], dim=1)

    extrinsics[..., :3, :] = torch.cat(
        [batch.input_w2cs.to(dev_b), batch.aux_w2cs.to(dev_b)], dim=1
    )

    print("intrin")
    print(batch.input_intrin)
    print(out["intrinsics"])

    print("extrin")
    print(batch.input_w2cs)
    print(out["extrinsics"])

    intrinsics = torch.cat(
        [batch.input_intrin.to(dev_b), batch.aux_intrin.to(dev_b)], dim=1
    )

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

    render_colors_in = render_colors[:, :6]
    render_colors_aux = render_colors[:, 6:]

    rgb_truth = torch.cat([batch.input_imgs.to(dev_b), batch.aux_imgs.to(dev_b)], dim=1)

    mask_truth = torch.cat(
        [batch.input_masks.to(dev_b), batch.aux_masks.to(dev_b)], dim=1
    )

    masked_rgb = rgb_truth * mask_truth
    masked_rgb_in = masked_rgb[:, :6]
    masked_rgb_aux = masked_rgb[:, 6:]

    loss = nn.L1Loss()
    in_loss = loss(render_colors_in, masked_rgb_in)
    aux_loss = loss(render_colors_aux, masked_rgb_aux)
    alpha_loss = loss(render_alphas[:, :6], mask_truth[:, :6])

    gs_count = torch.count_nonzero(out["opacities"] > 0.05).detach()

    # fused_ssim outputs a SSIM score which is [0, 1] where
    # 0 is not similar at all and 1 is exactly the same.
    ssim_loss = 1.0 - fused_ssim(render_colors, masked_rgb)

    if hist:
        op_hist = wandb.Histogram(out["opacities"].detach().reshape(-1).cpu())
        scale_hist = wandb.Histogram(out["scales"].detach().reshape(-1).cpu())
        conf_hist = wandb.Histogram(out["depth_conf"].detach().reshape(-1).cpu())
    else:
        op_hist = None
        scale_hist = None
        conf_hist = None

    # s = torch.randint(0, 11, size=())
    s = 0

    return (
        Losses(
            in_loss=in_loss,
            aux_loss=aux_loss,
            alpha_loss=alpha_loss,
            ssim_loss=ssim_loss,
        ),
        gs_count,
        op_hist,
        scale_hist,
        conf_hist,
        render_colors[0, s].detach(),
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

    # dev_a = torch.device("cuda", local_rank * 2)
    # dev_b = torch.device("cuda", local_rank * 2 + 1)

    dev_a = torch.device("cuda", local_rank)
    dev_b = torch.device("cuda", local_rank)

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

            losses, gs_count, op_hist, scale_hist, conf_hist, _ = step(
                model_ddp,
                batch,
                dev_a,
                dev_b,
                hist=(local_rank == 0 and curr_step % 25 == 0),
            )

            loss = losses.calc(config)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

            if local_rank == 0 and curr_step % 25 == 0:
                run.log(
                    {
                        "epoch": epoch,
                        "gs-count": gs_count.item(),
                        "opacity-hist": op_hist,
                        "scale-hist": scale_hist,
                        "conf-hist": conf_hist,
                        "step-loss": loss.item(),
                        "in-loss": losses.in_loss.item(),
                        "aux-loss": losses.aux_loss.item(),
                        "ssim-loss": losses.ssim_loss.item(),
                        "alpha-loss": losses.alpha_loss.item(),
                    },
                    step=curr_step,
                )
                pbar.set_description(f"Loss: {loss.item()}")

            if curr_step >= 25:
                break

            curr_step += 1

        distributed.all_reduce(epoch_loss, op=distributed.ReduceOp.SUM)
        distributed.all_reduce(num_batches, op=distributed.ReduceOp.SUM)

        scheduler.step()

        with torch.no_grad():
            model.eval()
            val_loss = torch.tensor(0, device=dev_b, dtype=torch.float32)
            num_val_batches = torch.tensor(0, device=dev_b, dtype=torch.float32)

            renders = []
            for batch in val_loader:
                losses, gs_count, _, _, _, render = step(
                    model_ddp,
                    batch,
                    dev_a,
                    dev_b,
                )

                val_loss += losses.calc(config)
                num_val_batches += 1

                if local_rank == 0:
                    renders.append(wandb.Image(render.cpu(), caption=f"Sample {batch}"))

                if num_val_batches >= 4:
                    break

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
                    "renders": renders,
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
