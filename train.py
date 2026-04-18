import logging
import sys
import os

from dataloader import SampleBatch
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torch.distributed as distributed

from tqdm import trange, tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import gsplat.rendering as rendering

from dataloader import AvaDataset
from model import AvaVGGT
from build_dataset import Sample, Capture

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)

IMG_SIZE = 518

TRAIN_PATH = "./dataset/train"
VAL_PATH = "./dataset/val"

BACKBONE_PATH = "./models/vggt.pt"

BATCH_SIZE = 1

LR = 1e-4
WEIGHT_DECAY = 1e-2
EPOCHS = 100


def step(model: AvaVGGT, batch: SampleBatch, dev_a, dev_b):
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
        _,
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

    ground_truth = torch.cat(
        [batch.input_imgs.to(dev_b), batch.aux_imgs.to(dev_b)], dim=1
    )

    loss = nn.L1Loss()

    return loss(render_colors, ground_truth.permute(0, 1, 3, 4, 2))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Cuda is required for rendering splats")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed.init_process_group(backend="nccl")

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
    val_loader: data.DataLoader[SampleBatch] = data.DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=dev_a,
        persistent_workers=True,
        collate_fn=SampleBatch.collate,
    )

    model = AvaVGGT(dev_a, dev_b)
    model.load_backbone(BACKBONE_PATH)

    model_ddp = nn.parallel.DistributedDataParallel(model)

    optimizer = optim.AdamW(
        (p for p in model_ddp.parameters() if p.requires_grad),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    pbar = tqdm(train_loader, disable=(local_rank != 0))
    for epoch in trange(EPOCHS):
        train_sampler.set_epoch(epoch)

        for batch_index, batch in enumerate(pbar):
            optimizer.zero_grad(set_to_none=True)

            loss = step(model_ddp, batch, dev_a, dev_b)
            loss.backward()
            optimizer.step()

            if local_rank == 0:
                pbar.set_description(f"Loss: {loss.item()}")

        scheduler.step()

    distributed.destroy_process_group()


if __name__ == "__main__":
    with logging_redirect_tqdm():
        main()
