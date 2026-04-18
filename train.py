import logging
import sys

from dataloader import SampleBatch
from pathlib import Path

import torch
import torch.optim as optim
import torch.utils.data as data

from tqdm import trange, tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from dataloader import AvaDataset
from model import AvaVGGT
from build_dataset import Sample, Capture

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)

TRAIN_PATH = "./dataset/train"
VAL_PATH = "./dataset/val"

BACKBONE_PATH = "./models/vggt.pt"

BATCH_SIZE = 1

LR = 1e-4
WEIGHT_DECAY = 1e-2
EPOCHS = 100


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Cuda is required for rendering splats")
    device = torch.device("cuda")

    train_dataset = AvaDataset(Path(TRAIN_PATH))
    train_loader: data.DataLoader[SampleBatch] = data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=device,
        persistent_workers=True,
        collate_fn=SampleBatch.collate,
    )

    val_dataset = AvaDataset(Path(VAL_PATH))
    val_loader: data.DataLoader[SampleBatch] = data.DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=device,
        persistent_workers=True,
        collate_fn=SampleBatch.collate,
    )

    model: AvaVGGT = AvaVGGT().to(device)
    model.load_backbone(BACKBONE_PATH, device)

    optimizer = optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    for epoch in trange(EPOCHS):
        for batch_index, batch in enumerate(tqdm(train_loader)):
            batch: SampleBatch
            # batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            gs_params = model(batch.input_imgs.to(device))
            logger.info(gs_params["means"].mean())
            del gs_params
            del batch


if __name__ == "__main__":
    with logging_redirect_tqdm():
        main()
