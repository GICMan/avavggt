import argparse
import tomllib
import csv
import random
import logging
import sys
import io
import zipfile
import requests
import time

from typing import Dict, List
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from itertools import batched

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

import viser.transforms as transform
import numpy as np
from PIL import Image
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm


@dataclass(frozen=True)
class Config:
    ava_bucket: str
    seed: int

    # data splitting
    train_ratio: float
    val_ratio: float

    num_views: int
    num_aux: int
    num_frames: int
    view_angle: float
    max_samples: int

    cache: bool


@dataclass(frozen=True)
class Capture:
    base_path: str
    mcd: str
    sid: str
    mct: str

    @property
    def folder(self) -> str:
        return f"{self.mcd}--{self.mct}--{self.sid}"

    def get(self, asset: str):
        return requests.get(f"{self.base_path}/{self.folder}/decoder/{asset}")


@dataclass(frozen=True)
class Sample:
    source: Capture
    frame_id: str

    input_cam_ids: List[str]
    input_imgs: np.Array
    input_masks: np.Array
    input_c2ws: np.Array
    input_intrin: np.Array

    aux_cam_ids: List[str]
    aux_imgs: np.Array
    aux_masks: np.Array
    aux_c2ws: np.Array
    aux_intrin: np.Array

    def write(self):
        path = Path(f"./tmp/{self.source.folder}/{self.frame_id:06d}.npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self)
        return path


ORIGINAL_FRAME_WIDTH = 2668


class Camera:
    def __init__(self, cap, cam, w2h_rot, w2h_transl, orient_rot):
        self.id = cam["cameraId"]
        self.cap = cap
        self.intrins = np.asarray(cam["K"], dtype=np.float64).T

        self.frame_ids = []

        # world to camera
        w2c = np.asarray(cam["T"], dtype=np.float64).T

        w2c_rot = w2c[:3, :3]
        w2c_transl = w2c[:3, 3]

        c2w_rot = orient_rot @ w2h_rot @ w2c_rot.T
        c2w_transl = orient_rot @ (w2h_rot @ (-w2c_rot.T @ w2c_transl) + w2h_transl)

        # creates a 3x4 transformation matrix
        self.c2w = np.concatenate([c2w_rot, c2w_transl[:, None]], axis=1)

    @property
    def position(self):
        return self.c2w[:3, 3]

    def add_frame_ids(self, frame_ids):
        self.frame_ids = self.frame_ids + frame_ids

    def _fetch(self, asset, path: Path | None):
        while True:
            try:
                with self.cap.get(f"{asset}/cam{self.id}.zip") as res:
                    res.raise_for_status()
                    if path is not None:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with open(path, "wb") as f:
                            f.write(res.content)
                    return zipfile.ZipFile(io.BytesIO(res.content))
            except requests.exceptions.HTTPError as e:
                logger.error(f"fetch failed: {e}")
                time.sleep(10)

    def fetch(self, cache=True):
        """Fetch the zip file for the camera images and segments and cache it to disk"""
        if len(self.frame_ids) == 0:
            return False

        if cache:
            img_cache = Path(f"./tmp/{self.cap.folder}/images/cam{self.id}.zip")
            try:
                img_zip = zipfile.ZipFile(img_cache)
            except FileNotFoundError, zipfile.BadZipfile:
                img_zip = self._fetch("image", img_cache)

            seg_cache = Path(f"./tmp/{self.cap.folder}/segmentation/cam{self.id}.zip")
            try:
                seg_zip = zipfile.ZipFile(seg_cache)
            except FileNotFoundError:
                seg_zip = self._fetch("segmentation_parts", seg_cache)
        else:
            img_zip = self._fetch("image", None)
            seg_zip = self._fetch("segmentation_parts", None)

        self.imgs = {}
        self.masks = {}
        self.intrins_by_frame = {}

        for frame_id in self.frame_ids:
            try:
                with seg_zip.open(f"cam{self.id}/{frame_id:06d}.png") as f:
                    seg = Image.open(f)
                    mask = np.array(seg) != 0
                    ys, _ = np.nonzero(mask)
                    y_crop = np.min(ys)
                    binary_mask = mask.astype(np.uint8) * 255

                with img_zip.open(f"cam{self.id}/{frame_id:06d}.avif") as f:
                    img = Image.open(f)
                    box = (0, y_crop, img.width, y_crop + img.width)
                    cropped_img = img.crop(box)
                    cropped_mask = Image.fromarray(binary_mask).crop(box)

                scale = 518 / img.width
                intrins = self.intrins.copy()
                intrins[:2, :] *= img.width / ORIGINAL_FRAME_WIDTH
                intrins[1, 2] -= y_crop
                intrins[:2, :] *= scale

                resized_img = cropped_img.resize((518, 518))
                resized_mask = cropped_mask.resize((518, 518))

                self.imgs[frame_id] = np.asarray(resized_img)
                self.masks[frame_id] = np.asarray(resized_mask)
                self.intrins_by_frame[frame_id] = intrins
            except KeyError:
                logger.warning(
                    f"Frame id could not be found {self.cap.folder}/{self.id}/{frame_id:006d}"
                )

        return True


class DatasetBuilder:
    def __init__(self, config_path, no_train):
        with open(config_path, "rb") as f:
            self.c = Config(**tomllib.load(f))

        self.no_train = no_train

        logger.info("Config loaded")
        logger.info(f"Random seed: {self.c.seed}")

        random.seed(self.c.seed)

    def _split_data(self) -> Dict[str, List[Capture]]:
        """
        Reads a list of capture ids (each capture is one subject) and
        randomly splits it up based on the given train, and validation ratios
        (test ratio is implied).
        """
        logger.info("Reading id list csv")
        with open("256_ids.csv", newline="") as file:
            csv_reader = csv.DictReader(file)
            ids = list(csv_reader)
            random.shuffle(ids)

        logger.info("Creating capture objects")
        captures = []
        for record in ids:
            capture = Capture(
                base_path=self.c.ava_bucket,
                mcd=record["mcd"],
                sid=record["sid"],
                mct=record["mct"],
            )
            captures.append(capture)

        logger.info(
            f"Generating split - train: {self.c.train_ratio} "
            f"val: {self.c.val_ratio} "
            f"test (implied): {1 - self.c.train_ratio - self.c.val_ratio:.2f}"
        )
        num_captures = len(captures)
        num_train = int(num_captures * self.c.train_ratio)
        num_val = int(num_captures * self.c.val_ratio)

        return {
            # plus one makes a nice even split at 0.8, 0.1, 0.1
            "train": captures[:num_train],
            "val": captures[num_train : num_train + num_val + 1],
            "test": captures[num_train + num_val + 1 :],
        }

    def _create_samples(self, cap: Capture, pbar) -> List[Sample]:
        """
        Create samples from a list of captures. For each capture:
            1. Retrieve frame ids
            2. Pick the first frame id and use it to retrieve the reference
                head pose. This head pose will be used as the origin for
                our new world coordinate frame.
            3. Retrieve the camera calibration and use it to orient all
                cameras in the new world frame
            4. Cast rays to pick 6 input views
            5. Filter view for auxiliary and then randomly sample
            6. Retrieve images and masks for each sampled view
        """
        logger.info(f"------ Sampling capture: {cap.folder} ------")

        with cap.get("frame_list.csv") as res:
            frame_ids = [
                int(frame["frame_id"])
                for frame in csv.DictReader(res.text.splitlines())
            ]
        logger.info(f"frame list retrieved")

        with cap.get("head_pose/head_pose.zip") as res:
            head_pose_zip = zipfile.ZipFile(io.BytesIO(res.content))

        # note that we use the head pose in the first frame as it is
        # expected to be somewhat neutral, forward facing.
        # be sure to pad frame_id with zeros in file name.
        # Sometimes chunks frames were removed, so we brute force until we find
        # some.
        for frame_id in frame_ids:
            try:
                with head_pose_zip.open(f"{frame_id:06d}.txt") as f:
                    head2world = np.vstack([np.loadtxt(f), np.asarray([0, 0, 0, 1])])
                logger.info(f"head pose retrieved")
                break
            except KeyError:
                frame_ids.remove(frame_id)
                logger.warning("frame_id not found")

        w2h_rot = head2world[:3, :3].T
        w2h_transl = -w2h_rot @ head2world[:3, 3]

        # the default coordinate frame using one of the frontal cameras
        # as a reference with it's line of sight being the z axis.
        # We re-orient, so coordinate frame is upright.
        orient_rot = transform.SO3.from_x_radians(np.pi / 2).as_matrix()

        with cap.get("camera_calibration.json") as res:
            calibration = res.json()["KRT"]
        logger.info(f"camera calibration retrieved")

        cams: List[Camera] = []
        cam_pos = []
        for cam in calibration:
            c = Camera(cap, cam, w2h_rot, w2h_transl, orient_rot)
            cams.append(c)
            cam_pos.append(c.position)
        cam_pos = np.stack(cam_pos)

        input_cams = []
        remaining_cams = cams.copy()
        # ensure rays are oriented the same as the front of the head
        OFFSET = -np.pi / 2
        # degrees to radians
        angle = self.c.view_angle * np.pi / 180
        for i in np.linspace(-angle, angle, num=self.c.num_views):
            # apply vector math to find point closest to line in direction
            # of unit vector dir_vec
            dir_vec = np.array([np.cos(OFFSET + i), np.sin(OFFSET + i), 0])
            proj = np.dot(cam_pos, dir_vec)
            proj = np.maximum(proj, 0)

            closest_point = proj[:, None] * dir_vec[None, :]
            distances = np.linalg.norm(cam_pos - closest_point, axis=1)
            min_idx = np.argmin(distances)
            # ensure the same camera isn't picked again
            cam_pos[min_idx] = [0, 0, 1_000_000]
            input_cams.append(cams[min_idx])
            remaining_cams.remove(cams[min_idx])

        logger.info("input cameras selected:")
        logger.info([cam.id for cam in input_cams])

        # the frontal cameras lie in the direction of the negative y-axis
        # relative to the origin (the head pose location). Pick only cameras
        # on the frontal side of the head by comparing the y location to zero.
        filtered_remaining = [cam for cam in remaining_cams if cam.position[1] < 0]

        logger.info(f"cameras remaining: {len(filtered_remaining)}/80")

        # sample 2 extra frames in case up to 2 of the samples are bad and have
        # to be discarded. They may be bad if there are dropped frames on a
        # specific camera.
        sampled_frames = random.sample(frame_ids, self.c.num_frames + 2)
        logger.info(f"frames sampled: {sampled_frames}")

        # with ThreadPoolExecutor(max_workers=8) as ex:
        #     ex.map(lambda cam: cam.fetch(self.c.cache), input_cams)
        for cam in input_cams:
            cam.add_frame_ids(sampled_frames)

        aux_cams = {}
        for frame_id in sampled_frames:
            c = random.sample(filtered_remaining, self.c.num_aux)
            aux_cams[frame_id] = c
            for cam in c:
                cam.add_frame_ids([frame_id])

        dl_pbar = tqdm(total=len(filtered_remaining) + 6)
        for cam in cams:
            if cam.fetch(cache=self.c.cache):
                dl_pbar.update(1)

        logger.info("Sampling...")
        samples = []
        for frame_id in sampled_frames:
            aux_imgs = []
            aux_masks = []
            input_imgs = []
            input_masks = []

            try:
                for cam in aux_cams[frame_id]:
                    aux_imgs.append(cam.imgs[frame_id])
                    aux_masks.append(cam.masks[frame_id])
                for cam in input_cams:
                    input_imgs.append(cam.imgs[frame_id])
                    input_masks.append(cam.masks[frame_id])

            except KeyError:
                # randomly pick new frames until on is found
                # that has not been choosen yet
                logger.warning("frame not found")
                # new_frame_id = random.choice(frame_ids)
                # while new_frame_id in sampled_frames:
                #     new_frame_id = random.choice(frame_ids)
                # sampled_frames.appned(new_frame_id)
                continue

            s = Sample(
                source=cap,
                frame_id=frame_id,
                input_cam_ids=[cam.id for cam in input_cams],
                input_masks=np.stack(input_masks),
                input_imgs=np.stack(input_imgs),
                input_c2ws=np.stack([cam.c2w for cam in input_cams]),
                input_intrin=np.stack(
                    [cam.intrins_by_frame[frame_id] for cam in input_cams]
                ),
                aux_cam_ids=[cam.id for cam in aux_cams[frame_id]],
                aux_masks=np.stack(aux_masks),
                aux_imgs=np.stack(aux_imgs),
                aux_c2ws=np.stack([cam.c2w for cam in aux_cams[frame_id]]),
                aux_intrin=np.stack(
                    [cam.intrins_by_frame[frame_id] for cam in aux_cams[frame_id]]
                ),
            )
            samples.append(s.write())

        if len(samples) < self.c.num_frames:
            logger.error(
                f"too many dropped frames to achieve"
                f"desired number of samples! Capture: {cap.folder}"
            )

        pbar.update(1)
        return samples[: self.c.num_frames]

    def build(self):
        captures = self._split_data()
        logger.info(
            f"Split complete - train: {len(captures['train'])} "
            f"val: {len(captures['val'])} "
            f"test (implied): {len(captures['test'])}"
        )

        if self.no_train:
            del captures["train"]

        tqdm.set_lock(Lock())

        for key, caps in captures.items():
            pbar = tqdm(total=len(caps))
            samples = []
            with ThreadPoolExecutor(max_workers=4) as ex:
                futures = [ex.submit(self._create_samples, cap, pbar) for cap in caps]
                for future in as_completed(futures):
                    samples.extend(future.result())

            random.shuffle(samples)
            batched_samples = batched(samples, 10)
            save_path = Path(f"./dataset/{key}")
            save_path.mkdir(parents=True, exist_ok=True)
            for i, batch in enumerate(batched_samples):
                collected = []
                for path in batch:
                    collected.append(np.load(path, allow_pickle=True))

                np.save(save_path / f"shard{i:03d}", collected)


def main():
    parser = argparse.ArgumentParser(
        description="Builds a custom dataset for finetuning"
        "VGGT based on the AVA-256 decoder dataset."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./config.toml",
        help="Path to config toml file",
    )
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Remake training set?",
    )
    args = parser.parse_args()

    with logging_redirect_tqdm():
        builder = DatasetBuilder(args.config, args.no_train)
        builder.build()


if __name__ == "__main__":
    main()
