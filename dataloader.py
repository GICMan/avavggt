import functools
import time
import bisect

from pathlib import Path
from build_dataset import Sample, Capture
from typing import List
from dataclasses import dataclass

import torch
import torch.utils.data as data

import numpy as np

from util import orient


@dataclass(frozen=True)
class SampleTensor:
    source: Capture
    frame_id: str

    input_cam_ids: List[str]
    input_imgs: torch.Tensor
    input_masks: torch.Tensor
    input_w2cs: torch.Tensor
    input_intrin: torch.Tensor

    aux_cam_ids: List[str]
    aux_imgs: torch.Tensor
    aux_masks: torch.Tensor
    aux_w2cs: torch.Tensor
    aux_intrin: torch.Tensor

    @staticmethod
    def _convert_extrinsics(
        input_c2ws: np.ndarray, aux_c2ws: np.ndarray
    ) -> torch.Tensor:
        """Convert camera-to-worlds to oriented world-to-cameras. This
        is because Gsplat expects world-to-cameras, and we apply the same
        orientation process to the output of VGGT for consistent world
        orientation.
        """
        c2ws = torch.cat(
            [
                torch.from_numpy(input_c2ws).to(torch.float32),
                torch.from_numpy(aux_c2ws).to(torch.float32),
            ],
            dim=0,
        )

        c2w_rot = c2ws[:, :3, :3]
        c2w_transl = c2ws[:, :3, 3]

        w2c_rot = c2w_rot.transpose(-1, -2)
        w2c_transl = (-w2c_rot @ c2w_transl.unsqueeze(-1)).squeeze(-1)

        w2c_oriented, _ = orient(
            # add batch dimension
            w2c_rot.unsqueeze(0),
            w2c_transl.unsqueeze(0),
        )

        # index to remove batch dimension, and split back up input and aux
        return w2c_oriented[0][:6], w2c_oriented[0][6:]

    @staticmethod
    def _convert_img(img: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(img).to(torch.float32).permute(0, 3, 1, 2) / 255.0

    @staticmethod
    def _convert_mask(mask: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(mask).to(torch.float32).unsqueeze(1) / 255.0

    @classmethod
    def from_sample(cls, sample: Sample) -> SampleTensor:
        input_w2cs, aux_w2cs = cls._convert_extrinsics(
            sample.input_c2ws, sample.aux_c2ws
        )

        return cls(
            source=sample.source,
            frame_id=sample.frame_id,
            # inputs
            input_cam_ids=sample.input_cam_ids,
            input_imgs=cls._convert_img(sample.input_imgs),
            input_masks=cls._convert_mask(sample.input_masks),
            input_w2cs=input_w2cs,
            input_intrin=torch.from_numpy(sample.input_intrin).to(torch.float32),
            # aux
            aux_cam_ids=sample.aux_cam_ids,
            aux_imgs=cls._convert_img(sample.aux_imgs),
            aux_masks=cls._convert_mask(sample.aux_masks),
            aux_w2cs=aux_w2cs,
            aux_intrin=torch.from_numpy(sample.aux_intrin).to(torch.float32),
        )


@dataclass
class SampleBatch:
    sources: List[Capture]
    frame_ids: List[str]

    input_cam_ids: List[List[str]]
    input_imgs: torch.Tensor
    input_masks: torch.Tensor
    input_w2cs: torch.Tensor
    input_intrin: torch.Tensor

    aux_cam_ids: List[List[str]]
    aux_imgs: torch.Tensor
    aux_masks: torch.Tensor
    aux_w2cs: torch.Tensor
    aux_intrin: torch.Tensor

    def to(self, device: torch.device):
        for attr, val in self.__dict__.items():
            if isinstance(val, torch.Tensor):
                setattr(self, attr, val.to(device))

    @classmethod
    def collate(cls, batch: List[SampleTensor]) -> BatchSample:
        return cls(
            sources=[s.source for s in batch],
            frame_ids=[s.frame_id for s in batch],
            # inputs
            input_cam_ids=[s.input_cam_ids for s in batch],
            input_imgs=torch.stack([s.input_imgs for s in batch], dim=0),
            input_masks=torch.stack([s.input_masks for s in batch], dim=0),
            input_w2cs=torch.stack([s.input_w2cs for s in batch], dim=0),
            input_intrin=torch.stack([s.input_intrin for s in batch], dim=0),
            # aux
            aux_cam_ids=[s.aux_cam_ids for s in batch],
            aux_imgs=torch.stack([s.aux_imgs for s in batch], dim=0),
            aux_masks=torch.stack([s.aux_masks for s in batch], dim=0),
            aux_w2cs=torch.stack([s.aux_w2cs for s in batch], dim=0),
            aux_intrin=torch.stack([s.aux_intrin for s in batch], dim=0),
        )


class AvaDataset(data.Dataset):
    def __init__(self, path: Path):
        """
        Args:
            path: (Path) path too folder containing shards
        """
        self.path = path
        self.shards = sorted(self.path.glob("*.npy"))
        if not self.shards:
            raise FileNotFoundError(f"No shards found in {self.path}")

        self.lengths = []
        self.offsets = [0]
        for shard_path in self.shards:
            shard = np.load(shard_path, allow_pickle=True)
            self.lengths.append(len(shard))
            self.offsets.append(self.offsets[-1] + len(shard))

    def __len__(self) -> int:
        return sum(self.lengths)

    # cache the load results since we'll be jumping between shards
    @functools.lru_cache(maxsize=12)
    def _load_shard(self, index: int):
        return np.load(self.shards[index], allow_pickle=True)

    def __getitem__(self, index: int) -> SampleTensor:
        shard_idx = bisect.bisect_right(self.offsets, index) - 1
        sample = self._load_shard(shard_idx)[index - self.offsets[shard_idx]].item()

        return SampleTensor.from_sample(sample)


TRAIN_PATH = "./dataset/train"
VAL_PATH = "./dataset/val"

BATCH_SIZE = 16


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

    start = time.perf_counter()
    for batch in train_loader:
        batch: SampleBatch
        print(batch.frame_ids)
    end = time.perf_counter()

    print(f"Elapsed {end - start:0.4f} seconds")


if __name__ == "__main__":
    main()
