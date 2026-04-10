import argparse
import tomllib
import csv
import random
import logging
import sys
import io
import zipfile
import requests

from typing import Dict, List
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)


import viser.transforms as transform
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Config:
    ava_bucket: str
    seed: int

    # data splitting
    id_list: str
    train_ratio: float
    val_ratio: float

    num_views: int
    num_aux: int
    num_frames: int
    view_angle: float
    max_samples: int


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

    # def asset_url(self, asset: str) -> str:
    #     return f"{self.base_path}/{self.folder}/decoder/{asset}"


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


class Camera:
    def __init__(self, cap, cam, w2h_rot, w2h_transl, orient_rot):
        self.id = cam["cameraId"]
        self.cap = cap
        self.intrins = np.asarray(cam["K"], dtype=np.float64).T

        # world to camera
        w2c = np.asarray(cam["T"], dtype=np.float64).T

        w2c_rot = w2c[:3, :3]
        w2c_transl = w2c[:3, 3]

        c2w_rot = orient_rot @ w2h_rot @ w2c_rot.T
        c2w_transl = orient_rot @ (w2h_rot @ (-w2c_rot.T @ w2c_transl) + w2h_transl)

        # creates a 3x4 transformation matrix
        self.c2w = np.concat([c2w_rot, c2w_transl[:, None]], axis=1)

    @property
    def position(self):
        return self.c2w[:3, 3]

    def _get_img(self, frame_id):
        # cache zip
        path = Path(f"./tmp/{self.cap.folder}/imgs/cam{self.id}.zip")
        try:
            images_zip = zipfile.ZipFile(path)
            logger.info("-> Zip cached")
        except FileNotFoundError:
            logger.info("-> Zip not found fetching...")
            with self.cap.get(f"image/cam{self.id}.zip") as res:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "wb") as f:
                    f.write(res.content)
                images_zip = zipfile.ZipFile(io.BytesIO(res.content))
            logger.info("-> Done.")

        with images_zip.open(f"cam{self.id}/{frame_id:06d}.avif") as f:
            img = Image.open(f)
            img.load()
            return img

    def _get_seg(self, frame_id):
        # cache zip
        path = Path(f"./tmp/{self.cap.folder}/masks/cam{self.id}.zip")
        try:
            images_zip = zipfile.ZipFile(path)
            logger.info("-> Zip cached")
        except:
            logger.info("-> Zip not found fetching...")
            with self.cap.get(f"segmentation_parts/cam{self.id}.zip") as res:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "wb") as f:
                    f.write(res.content)
                images_zip = zipfile.ZipFile(io.BytesIO(res.content))
            logger.info("-> Done.")

        with images_zip.open(f"cam{self.id}/{frame_id:06d}.png") as f:
            img = Image.open(f)
            img.load()
            return img

    def get_img(self, frame_id):
        logger.info(f"Fetching image cam{self.id}/{frame_id}")
        img = self._get_img(frame_id)
        logger.info("-> Fetching mask")
        seg = self._get_seg(frame_id)

        mask = np.array(seg) != 0
        ys, _ = np.nonzero(mask)
        y_crop = np.min(ys)
        binary_mask = mask.astype(np.uint8) * 255

        box = (0, y_crop, img.width, y_crop + img.width)
        cropped_img = img.crop(box)
        cropped_mask = Image.fromarray(binary_mask).crop(box)

        resized_img = cropped_img.resize((518, 518))
        resized_mask = cropped_mask.resize((518, 518))

        logger.info("-> Cropped & resized")

        return np.asarray(resized_img), np.asarray(resized_mask)


class DatasetBuilder:
    def __init__(self, config_path):
        with open(config_path, "rb") as f:
            self.c = Config(**tomllib.load(f))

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
        with open(self.c.id_list, newline="") as file:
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

    def _create_samples(self, captures: List[Capture], path: Path) -> List[Sample]:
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
        path.mkdir(parents=True, exist_ok=True)
        samples = []
        curr_sample = 0
        curr_shard = 0
        for cap in captures:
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
            # be sure to pad frame_id with zeros in file name
            with head_pose_zip.open(f"{frame_ids[0]:06d}.txt") as f:
                head2world = np.vstack([np.loadtxt(f), np.asarray([0, 0, 0, 1])])

            logger.info(f"head pose retrieved")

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
                input_cams.append(cams[min_idx])
                remaining_cams.pop(min_idx)

            logger.info("input cameras selected:")
            logger.info([cam.id for cam in input_cams])

            # the frontal cameras lie in the direction of the negative y-axis
            # relative to the origin (the head pose location). Pick only cameras
            # on the frontal side of the head by comparing the y location to zero.
            filtered_remaining = [cam for cam in remaining_cams if cam.position[1] < 0]

            logger.info(f"cameras remaining: {len(filtered_remaining)}/80")

            sampled_frames = random.sample(frame_ids, self.c.num_frames)

            logger.info("Sampling...")
            for frame_id in sampled_frames:
                logger.info(
                    f"Frame: {frame_id}, Sample: {curr_sample}/100, Shard {curr_shard}"
                )
                input_imgs = []
                input_masks = []
                for cam in input_cams:
                    img, mask = cam.get_img(frame_id)
                    input_imgs.append(img)
                    input_masks.append(mask)

                aux_cams = random.sample(filtered_remaining, self.c.num_aux)
                aux_imgs = []
                aux_masks = []
                for cam in aux_cams:
                    img, mask = cam.get_img(frame_id)
                    aux_imgs.append(img)
                    aux_masks.append(mask)

                samples.append(
                    Sample(
                        source=cap,
                        frame_id=frame_id,
                        input_cam_ids=[cam.id for cam in input_cams],
                        input_masks=np.stack(input_masks),
                        input_imgs=np.stack(input_imgs),
                        input_c2ws=np.stack([cam.c2w for cam in input_cams]),
                        input_intrin=np.stack([cam.intrins for cam in input_cams]),
                        aux_cam_ids=[cam.id for cam in aux_cams],
                        aux_masks=np.stack(aux_masks),
                        aux_imgs=np.stack(aux_imgs),
                        aux_c2ws=np.stack([cam.c2w for cam in aux_cams]),
                        aux_intrin=np.stack([cam.intrins for cam in aux_cams]),
                    )
                )

                curr_sample += 1
                if curr_sample > self.c.max_samples:
                    np.save(path / f"shard{curr_shard:03d}.npy", samples)
                    samples = []
                    curr_shard += 1

        return samples

    def build(self):
        captures = self._split_data()
        logger.info(
            f"Split complete - train: {len(captures['train'])} "
            f"val: {len(captures['val'])} "
            f"test (implied): {len(captures['test'])}"
        )

        self._create_samples(captures["train"], Path("dataset/train/"))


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
    args = parser.parse_args()

    builder = DatasetBuilder(args.config)
    builder.build()


if __name__ == "__main__":
    main()
