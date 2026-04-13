import zipfile
import argparse
import csv
import io
import time
from dataclasses import dataclass
import requests
from pathlib import Path

import numpy as np
import viser
import trimesh
from PIL import Image
import viser.transforms as transform

BUCKET_PATH = (
    "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/4TB"
)


@dataclass(frozen=True)
class Capture:
    mcd: str
    sid: str
    mct: str

    @property
    def folder(self) -> str:
        return f"{self.mcd}--{self.mct}--{self.sid}"

    def asset_url(self, asset: str) -> str:
        return f"{BUCKET_PATH}/{self.folder}/decoder/{asset}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display AVA-256 decoder camera poses in 3D with viser."
    )
    parser.add_argument(
        "--capture-index",
        type=int,
        required=True,
        help="Zero-based row index into 256_ids.csv",
    )
    return parser.parse_args()


ID_FILE = Path("./256_ids.csv")


def main():
    args = parse_args()
    server = viser.ViserServer()

    # create capture object from an id at the index given in args
    with open(ID_FILE, newline="") as file:
        csv_reader = csv.DictReader(file)
        ids = list(csv_reader)
        cap_dict = ids[args.capture_index]
        capture = Capture(mcd=cap_dict["mcd"], sid=cap_dict["sid"], mct=cap_dict["mct"])

    # first lets get a list of frames for the given capture and
    # pick out the first frame id to work with
    with requests.get(capture.asset_url("frame_list.csv")) as res:
        frame_ids = [
            int(frame["frame_id"]) for frame in csv.DictReader(res.text.splitlines())
        ]
        frame_id = 67036
        # frame_id = frame_ids[len(frame_ids) // 2]

    print(f"Capture: {capture.folder}, frame: {frame_id}")

    # read in the head pose to figure out a reference for a coordinates
    with requests.get(capture.asset_url("head_pose/head_pose.zip")) as res:
        head_pose_zip = zipfile.ZipFile(io.BytesIO(res.content))
        # be sure to pad frame_id with zeros in file name
        with head_pose_zip.open(f"{frame_id:06d}.txt") as f:
            head2world = np.vstack([np.loadtxt(f), np.asarray([0, 0, 0, 1])])

    LOAD_HEAD = False
    if LOAD_HEAD:
        VERTS_URL = "kinematic_tracking/registration_vertices.zip"
        with requests.get(capture.asset_url(VERTS_URL)) as res:
            mesh_verts_zip = zipfile.ZipFile(io.BytesIO(res.content))
            with mesh_verts_zip.open(f"{frame_id:06d}.ply") as f:
                mesh = trimesh.load(f, file_type="ply")
                verts = np.asarray(mesh.vertices, dtype=np.float64)

        # parse topology manually because trimesh indexing is not preserved
        with open("./face_topology.obj") as f:
            face_lst = []
            for line in f:
                if not line.startswith("f "):
                    continue
                indices = []
                for token in line.split()[1:]:
                    vertex_index = token.split("/")[0]
                    indices.append(int(vertex_index) - 1)
                face_lst.append(indices)
            faces = np.asarray(face_lst, dtype=np.int32)

        server.scene.add_mesh_simple(
            "/world/head",
            vertices=verts,
            faces=faces,
            scale=0.01,
            wxyz=transform.SO3.from_x_radians(np.pi / 2).wxyz,
        )

    w2h_rot = head2world[:3, :3].T
    w2h_transl = -w2h_rot @ head2world[:3, 3]

    orient_rot = transform.SO3.from_x_radians(np.pi / 2).as_matrix()

    camera_ids = []
    camera_transl = []
    camera_rot = []
    with requests.get(capture.asset_url("camera_calibration.json")) as res:
        calibration = res.json()["KRT"]

        for camera in calibration:
            intrinsics = np.asarray(camera["K"], dtype=np.float64).T
            # world to camera
            extrinsics = np.asarray(camera["T"], dtype=np.float64).T

            w2c_rot = extrinsics[:3, :3]
            w2c_transl = extrinsics[:3, 3]

            c2w_rot = orient_rot @ w2h_rot @ w2c_rot.T
            c2w_transl = orient_rot @ (w2h_rot @ (-w2c_rot.T @ w2c_transl) + w2h_transl)

            cx = intrinsics[0, 2]
            cy = intrinsics[1, 2]

            width = 2 * cx
            height = 2 * cy
            fy = intrinsics[1, 1]

            camera_ids.append(camera["cameraId"])
            camera_transl.append(c2w_transl)
            camera_rot.append(c2w_rot)

            server.scene.add_camera_frustum(
                f"/world/{camera["cameraId"]}",
                position=c2w_transl * 0.01,
                fov=2 * np.atan(height / (2 * fy)),
                aspect=width / height,
                scale=0.2,
                wxyz=transform.SO3.from_matrix(c2w_rot).wxyz,
            )

            server.scene.add_label(
                f"/world/{camera["cameraId"]}/label", text=camera["cameraId"]
            )

    camera_points = np.stack(camera_transl)

    LENGTH = 10
    OFFSET = -np.pi / 2
    ANGLE = np.pi / 2 * 0.9

    selected_ids = []
    selected_idx = []
    for i in np.linspace(-ANGLE, ANGLE, num=6):
        dir_vec = np.array([np.cos(OFFSET + i), np.sin(OFFSET + i), 0])

        proj = np.dot(camera_points, dir_vec)
        proj = np.maximum(proj, 0)

        closest_point = proj[:, None] * dir_vec[None, :]
        distances = np.linalg.norm(camera_points - closest_point, axis=1)
        min_dist = np.argmin(distances)
        selected_idx.append(min_dist)
        selected_ids.append(camera_ids[min_dist])

        server.scene.add_line_segments(
            f"/line/{i}",
            points=np.array(
                [
                    [
                        [0, 0, 0],
                        [LENGTH * np.cos(OFFSET + i), LENGTH * np.sin(OFFSET + i), 0],
                    ]
                ]
            ),
            colors=(255, 0, 255),
        )

    for i in range(6):
        with requests.get(capture.asset_url(f"image/cam{selected_ids[i]}.zip")) as res:
            images_zip = zipfile.ZipFile(io.BytesIO(res.content))
            with images_zip.open(f"cam{selected_ids[i]}/{frame_id:06d}.avif") as f:
                img = Image.open(f)

        with requests.get(
            capture.asset_url(f"segmentation_parts/cam{selected_ids[i]}.zip")
        ) as res:
            images_zip = zipfile.ZipFile(io.BytesIO(res.content))
            with images_zip.open(f"cam{selected_ids[i]}/{frame_id:06d}.png") as f:
                segmentation = Image.open(f)
                mask = np.array(segmentation) != 0
                ys, _ = np.nonzero(mask)
                y_crop = np.min(ys)
                binary = mask.astype(np.uint8) * 255
                binary_rgb = np.stack([binary, binary, binary], axis=-1)

        cropped_img = img.crop((0, y_crop, img.width, y_crop + img.width))

        IMG_SCALE = 0.002
        server.scene.add_image(
            name=f"mask/{selected_ids[i]}",
            image=binary_rgb,
            position=camera_transl[selected_idx[i]] * 0.01,
            wxyz=transform.SO3.from_matrix(camera_rot[selected_idx[i]]).wxyz,
            render_width=segmentation.width * IMG_SCALE,
            render_height=segmentation.height * IMG_SCALE,
        )

        server.scene.add_image(
            name=f"image/{selected_ids[i]}",
            image=np.asarray(cropped_img),
            position=camera_transl[selected_idx[i]] * 0.01,
            wxyz=transform.SO3.from_matrix(camera_rot[selected_idx[i]]).wxyz,
            render_width=cropped_img.width * IMG_SCALE,
            render_height=cropped_img.height * IMG_SCALE,
        )

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
