import argparse
import csv
import json
import math
import time
import io
import zipfile
from io import BytesIO
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import viser
import viser.transforms as vtf
import trimesh

BPATH = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/"


@dataclass(frozen=True)
class Capture:
    mcd: str
    sid: str
    mct: str

    @property
    def folder(self) -> str:
        return f"{self.mcd}--{self.mct}--{self.sid}"

    def decoder_url(self, size: str, asset: str) -> str:
        return f"{BPATH}{size}/{self.folder}/decoder/{asset}"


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
    parser.add_argument(
        "--captures-file",
        default="256_ids.csv",
        help="CSV with mcd,sid,mct columns",
    )
    parser.add_argument("--size", default="4TB", choices=["4TB", "8TB", "16TB", "32TB"])
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host interface for the viser server",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for the viser server",
    )
    parser.add_argument(
        "--frustum-scale",
        type=float,
        default=0.08,
        help="Scale factor for the rendered camera frustums in normalized scene units",
    )
    parser.add_argument(
        "--label-offset",
        type=float,
        default=0.03,
        help="Offset for camera labels along the optical axis in normalized scene units",
    )
    parser.add_argument(
        "--scene-scale",
        type=float,
        default=1.0,
        help="Overall scale applied after normalizing the rig radius to 1",
    )
    return parser.parse_args()


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url) as response:
        return response.read().decode("utf-8")


def fetch_json(url: str) -> dict[str, Any]:
    return json.loads(fetch_text(url))


def fetch_zip_members(url: str) -> zipfile.ZipFile:
    with urllib.request.urlopen(url) as response:
        archive_bytes = response.read()
    return zipfile.ZipFile(BytesIO(archive_bytes))


def load_obj_faces(path: Path) -> np.ndarray:
    faces: list[list[int]] = []
    for line in path.read_text().splitlines():
        if not line.startswith("f "):
            continue
        indices: list[int] = []
        for token in line.split()[1:]:
            vertex_index = token.split("/")[0]
            indices.append(int(vertex_index) - 1)
        if len(indices) >= 3:
            for i in range(1, len(indices) - 1):
                faces.append([indices[0], indices[i], indices[i + 1]])
    if not faces:
        raise ValueError(f"No faces found in {path}")
    return np.asarray(faces, dtype=np.int32)


def load_capture(captures_file: Path, capture_index: int) -> Capture:
    rows = list(csv.DictReader(captures_file.read_text().splitlines()))
    if capture_index < 0 or capture_index >= len(rows):
        raise IndexError(
            f"Capture index {capture_index} is out of range for {captures_file} ({len(rows)} rows)"
        )
    row = rows[capture_index]
    return Capture(mcd=row["mcd"], sid=row["sid"], mct=row["mct"])


def matrix_from_value(value: Any, *, rows: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if rows is not None and array.ndim == 1:
        if array.size % rows != 0:
            raise ValueError(
                f"Cannot reshape array of size {array.size} into {rows} rows"
            )
        array = array.reshape(rows, -1)
    return array


def get_intrinsics(item: dict[str, Any]) -> np.ndarray:
    if "intrin" in item:
        return matrix_from_value(item["intrin"], rows=3)
    if "K" in item:
        intrinsics = matrix_from_value(item["K"], rows=3)
        # AVA stores K for row-vector projection, with the principal point in the
        # last row. Transpose into the standard column-vector/OpenCV layout.
        if np.isclose(intrinsics[0, 2], 0.0) and np.isclose(intrinsics[1, 2], 0.0):
            intrinsics = intrinsics.T
        return intrinsics
    raise KeyError("Camera entry is missing intrinsics ('intrin' or 'K').")


def get_extrinsics(item: dict[str, Any]) -> tuple[np.ndarray, str]:
    if "extrin" in item:
        extrin = matrix_from_value(item["extrin"])
        if extrin.shape == (4, 4):
            return extrin[:3, :], "world_to_camera"
        if extrin.shape == (3, 4):
            return extrin, "world_to_camera"
        raise ValueError(f"Unsupported extrinsics shape: {extrin.shape}")

    if "T" in item:
        transform = matrix_from_value(item["T"])
        if transform.shape == (4, 4):
            return transform, "camera_to_world_row"

    if "R" in item and "T" in item:
        rotation = matrix_from_value(item["R"], rows=3)
        translation = matrix_from_value(item["T"]).reshape(3)
        return (
            np.concatenate([rotation, translation[:, None]], axis=1),
            "world_to_camera",
        )

    raise KeyError(
        "Camera entry is missing extrinsics ('extrin', 4x4 'T', or 'R'/'T')."
    )


def camera_id_of(item: dict[str, Any], fallback_index: int) -> str:
    raw = item.get("cameraId", item.get("camera_id", fallback_index))
    return str(raw)


def image_size_of(item: dict[str, Any], intrinsics: np.ndarray) -> tuple[float, float]:
    width = item.get("width", item.get("imageWidth"))
    height = item.get("height", item.get("imageHeight"))

    if width is not None and height is not None:
        return float(width), float(height)

    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    return 2.0 * cx, 2.0 * cy


def world_from_camera(
    extrinsics: np.ndarray, extrinsics_kind: str
) -> tuple[np.ndarray, np.ndarray]:
    if extrinsics_kind == "camera_to_world_row":
        rotation_row = extrinsics[:3, :3]
        translation_row = extrinsics[3, :3]
        rotation_cw = rotation_row.T
        return rotation_cw, translation_row

    if extrinsics_kind == "world_to_camera":
        rotation_wc = extrinsics[:, :3]
        translation_wc = extrinsics[:, 3]
        rotation_cw = rotation_wc.T
        camera_center = -rotation_cw @ translation_wc
        return rotation_cw, camera_center

    raise ValueError(f"Unsupported extrinsics kind: {extrinsics_kind}")


def load_cameras(capture: Capture, size: str) -> list[dict[str, Any]]:
    calibration = fetch_json(capture.decoder_url(size, "camera_calibration.json"))
    entries = calibration.get("KRT")
    if not isinstance(entries, list):
        raise ValueError("camera_calibration.json does not contain a 'KRT' list")

    cameras: list[dict[str, Any]] = []
    for index, item in enumerate(entries):
        intrinsics = get_intrinsics(item)
        extrinsics, extrinsics_kind = get_extrinsics(item)
        rotation_cw, position = world_from_camera(extrinsics, extrinsics_kind)
        width, height = image_size_of(item, intrinsics)

        fy = float(intrinsics[1, 1])
        fov = 2.0 * math.atan(height / (2.0 * fy))
        aspect = width / height

        cameras.append(
            {
                "camera_id": camera_id_of(item, index),
                "intrinsics": intrinsics,
                "extrinsics": extrinsics,
                "extrinsics_kind": extrinsics_kind,
                "rotation_cw": rotation_cw,
                "position": position,
                "width": width,
                "height": height,
                "fov": fov,
                "aspect": aspect,
            }
        )

    cameras.sort(key=lambda camera: camera["camera_id"])
    return cameras


def load_head_pose_reference(capture: Capture, size: str) -> np.ndarray:
    rows = list(
        csv.DictReader(
            fetch_text(capture.decoder_url(size, "frame_list.csv")).splitlines()
        )
    )
    frame_ids = [int(row["frame_id"]) for row in rows]
    if not frame_ids:
        raise ValueError("No frames found in frame_list.csv")

    frame_id = frame_ids[len(frame_ids) // 2]
    archive = fetch_zip_members(capture.decoder_url(size, "head_pose/head_pose.zip"))
    with archive.open(f"{frame_id:06d}.txt") as handle:
        head_pose = np.loadtxt(handle, dtype=np.float64)

    if head_pose.shape not in {(3, 4), (4, 4)}:
        raise ValueError(f"Unexpected head pose shape: {head_pose.shape}")
    return head_pose[:3, 3]


def load_head_mesh(
    capture: Capture, size: str, frame_id: int
) -> tuple[np.ndarray, np.ndarray]:
    archive = fetch_zip_members(
        capture.decoder_url(size, "kinematic_tracking/registration_vertices.zip")
    )
    with archive.open(f"{frame_id:06d}.ply") as handle:
        ply_bytes = handle.read()

    mesh = trimesh.load(io.BytesIO(ply_bytes), file_type="ply", process=False)
    if isinstance(mesh, trimesh.PointCloud):
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
    elif isinstance(mesh, trimesh.Trimesh):
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
    else:
        raise ValueError(
            f"Unsupported geometry type {type(mesh)!r} in {frame_id:06d}.ply"
        )

    head_pose_archive = fetch_zip_members(
        capture.decoder_url(size, "head_pose/head_pose.zip")
    )
    with head_pose_archive.open(f"{frame_id:06d}.txt") as handle:
        head_pose = np.loadtxt(handle, dtype=np.float64)
    if head_pose.shape not in {(3, 4), (4, 4)}:
        raise ValueError(f"Unexpected head pose shape: {head_pose.shape}")

    vertices_h = np.concatenate(
        [vertices, np.ones((vertices.shape[0], 1), dtype=np.float64)], axis=1
    )
    vertices_world = (head_pose[:3, :] @ vertices_h.T).T

    topology_path = Path("ava-256/assets/face_topology.obj")
    faces = load_obj_faces(topology_path)
    return vertices_world, faces


def add_camera_visuals(
    server: viser.ViserServer,
    capture: Capture,
    size: str,
    cameras: list[dict[str, Any]],
    frustum_scale: float,
    label_offset: float,
    scene_scale: float,
) -> None:
    # world_alignment = vtf.SO3.from_x_radians(math.pi / 2.0).as_matrix()
    positions = np.asarray([camera["position"] for camera in cameras], dtype=np.float64)
    center = load_head_pose_reference(capture, size)
    centered_positions = positions - center
    rig_radius = float(np.max(np.linalg.norm(centered_positions, axis=1)))
    if rig_radius <= 0.0:
        rig_radius = 1.0
    normalized_positions = centered_positions / rig_radius * scene_scale
    aligned_positions = (world_alignment @ normalized_positions.T).T

    server.scene.add_frame(
        "/world",
        wxyz=tuple(float(value) for value in vtf.SO3.from_matrix(world_alignment).wxyz),
        axes_length=0.2 * scene_scale,
        axes_radius=0.01 * scene_scale,
        origin_radius=0.02 * scene_scale,
    )

    frame_ids = [
        int(row["frame_id"])
        for row in csv.DictReader(
            fetch_text(capture.decoder_url(size, "frame_list.csv")).splitlines()
        )
    ]
    if frame_ids:
        mesh_frame_id = frame_ids[len(frame_ids) // 2]
        vertices_world, faces = load_head_mesh(capture, size, mesh_frame_id)
        centered_vertices = (vertices_world - center) / rig_radius * scene_scale
        aligned_vertices = (world_alignment @ centered_vertices.T).T
        server.scene.add_mesh_simple(
            "/head_mesh",
            vertices=aligned_vertices.astype(np.float32),
            faces=faces,
            color=(230, 200, 170),
            opacity=1.0,
            wxyz=vtf.SO3.from_matrix(world_alignment).wxyz,
        )

    for camera, position in zip(cameras, aligned_positions, strict=True):
        camera_id = camera["camera_id"]
        aligned_rotation_cw = world_alignment @ camera["rotation_cw"]
        wxyz = vtf.SO3.from_matrix(aligned_rotation_cw).wxyz

        server.scene.add_camera_frustum(
            f"/cameras/{camera_id}/frustum",
            fov=float(camera["fov"]),
            aspect=float(camera["aspect"]),
            scale=frustum_scale,
            line_width=2.0,
            color=(40, 110, 255),
            wxyz=tuple(float(value) for value in wxyz),
            position=tuple(float(value) for value in position),
        )

        label_position = position + aligned_rotation_cw @ np.array(
            [0.0, 0.0, label_offset], dtype=np.float64
        )
        server.scene.add_label(
            f"/cameras/{camera_id}/label",
            text=camera_id,
            position=tuple(float(value) for value in label_position),
            anchor="center-center",
            font_size_mode="screen",
            # font_scene_height=max(label_offset * 0.45, 0.018 * scene_scale),
            depth_test=True,
        )

    server.initial_camera.position = (
        2.2 * scene_scale,
        2.2 * scene_scale,
        1.4 * scene_scale,
    )
    server.initial_camera.look_at = (0.0, 0.0, 0.0)
    server.initial_camera.up_direction = (0.0, 0.0, 1.0)


def main() -> None:
    args = parse_args()
    capture = load_capture(Path(args.captures_file), args.capture_index)
    cameras = load_cameras(capture, args.size)

    server = viser.ViserServer(host=args.host, port=args.port)
    add_camera_visuals(
        server,
        capture,
        args.size,
        cameras,
        frustum_scale=args.frustum_scale,
        label_offset=args.label_offset,
        scene_scale=args.scene_scale,
    )

    print(f"Loaded {len(cameras)} cameras for {capture.folder}")
    print(f"Viser URL: http://{args.host}:{args.port}")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
