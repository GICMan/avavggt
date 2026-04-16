import logging
import sys

from typing import Dict, Tuple

import torch
import torch.nn as nn
import quatorch
from util import orient
from vggt.models.aggregator import Aggregator
from vggt.heads.dpt_head import DPTHead
from vggt.heads.camera_head import CameraHead

logger = logging.getLogger(__name__)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

IMG_SIZE = 518
PATCH_SIZE = 14
EMBED_DIM = 1024


class AvaVGGT(nn.Module):
    def __init__(self):
        super().__init__()

        # pre-trained modules, includes VGGT aggregator backbone
        # which apply many blocks of alternating frame and global
        # attention.
        self.aggregator = Aggregator(
            img_size=IMG_SIZE, patch_size=PATCH_SIZE, embed_dim=EMBED_DIM
        )
        # start with two pre-trained head, the camera which has a series
        # of transformer blocks, and the depth head which follows
        # the DPT architecture decoder which is has a convolution structure
        self.camera_head = CameraHead(dim_in=2 * EMBED_DIM)
        self.depth_head = DPTHead(
            dim_in=2 * EMBED_DIM,
            output_dim=2,
            activation="exp",
            conf_activation="expp1",
        )

    def load_backbone(self, checkpoint_path, device):
        vggt_state_dict = torch.load(checkpoint_path, map_location=device)

        aggregator_state_dict = extract_module(vggt_state_dict, "aggregator")
        self.aggregator.load_state_dict(aggregator_state_dict)

        camera_head_state_dict = extract_module(vggt_state_dict, "camera_head")
        self.camera_head.load_state_dict(camera_head_state_dict)

        depth_head_state_dict = extract_module(vggt_state_dict, "depth_head")
        self.depth_head.load_state_dict(depth_head_state_dict)

        logger.info("loaded backbone state dicts")

    def forward(self, imgs: torch.Tensor):
        """
        Args:
            imgs: torch.Tensor shape B, N, 3, H, W
        """
        device = next(self.parameters()).device

        features, patch_start_idx = self.aggregator(imgs)

        with torch.amp.autocast("cuda", enabled=False):
            camera_encodings = self.camera_head(features)[-1]

            extrinsics, intrinsics = decode_cameras(
                camera_encodings, img_size=(IMG_SIZE, IMG_SIZE), device=device
            )

            depth, depth_conf = self.depth_head(
                features, images=imgs, patch_start_idx=patch_start_idx
            )

        point_map, oriented_extrinsics = unproject_maps(depth, extrinsics, intrinsics)

        return oriented_extrinsics


def decode_cameras(
    camera_encodings: torch.Tensor, img_size: Tuple[int, int], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert camera encodings to extrinsic and intrinsic matrices

    Args:
        camera_encodings (torch.Tensor): encoded camera parameters
            with expected shape of (1, N, 9) where 1 is the batch size,
            N is the number of views, and 9 is a vector containing an
            absolute position 3 vector, a 4 vector rotation
            quaternion and a 2 vector containing the horizontal and vertical
            field of view.
        img_size (Tuple[int, int]): height and width of the input images, used
            to calculate the intrinsic matrix values. Assumed to be the same
            for all images.
    Returns:
        extrinsics (torch.Tensor): the world-to-camera matrices with shape (N, 4, 3)
        intrinsics (torch.Tensor): the camera parameters with shape (N, 3, 3)
    """
    transl_vec = camera_encodings[0, :, :3]

    # carefully creating the quat object based on the specified format
    # of the values predicted by the model
    rot_quat = quatorch.Quaternion(
        w=camera_encodings[0, :, 6],
        x=camera_encodings[0, :, 3],
        y=camera_encodings[0, :, 4],
        z=camera_encodings[0, :, 5],
    )
    rot_mat = rot_quat.normalize().to_rotation_matrix()

    extrinsics = torch.cat([rot_mat, transl_vec.unsqueeze(-1)], dim=-1)

    fov_y, fov_x = camera_encodings[0, :, 7], camera_encodings[0, :, 8]
    height, width = img_size
    fy = (height / 2.0) / torch.tan(fov_y / 2.0)
    fx = (width / 2.0) / torch.tan(fov_x / 2.0)

    num_views = camera_encodings.shape[1]

    intrinsics = torch.zeros(
        num_views, 3, 3, device=device, dtype=camera_encodings.dtype
    )

    intrinsics[:, 0, 0] = fx
    intrinsics[:, 1, 1] = fy
    intrinsics[:, 0, 2] = width / 2.0
    intrinsics[:, 1, 2] = height / 2.0
    intrinsics[:, 2, 2] = 1.0

    return extrinsics, intrinsics


def unproject_maps(
    depth_map: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Using camera parameters, convert the depth map to 3D point maps for each view and
    correctly orient the world coordinate frame.

    Args:
        depth_map (torch.Tensor): The depth maps with expected shape (1, N, S, S, 1)
            where 1 is the batch size, N is the number of views, S is the image size
            (square), and the final 1 is just there for some reason
        extrinsics (torch.Tensor): Extrinsic camera parameters as a standard world-to-camera
            matrix, expected shape of (N, 4, 3)
        intrinsics (torch.Tensor): Intrinsic camera parameters as standard matrix,
            expected shape of (N, 3, 3)

    Returns:
        point_map (torch.Tensor): Point maps with shape (N, S, S, 3)
            where N is the number of views S is the image size and 3
            is the 3D coordinates
        oriented_extrinsics (torch.Tensor): Camera extrinsics in the oriented coordinate
            frame with shape (6, 3, 3)
    """
    device = depth_map.device

    # convert depth maps to points in the local camera coordinate frame
    _, num_views, height, width, _ = depth_map.shape
    z = depth_map.view(num_views, height, width)

    # we add extra dimensions to enable broadcasting
    fx = intrinsics[:, 0, 0].view(num_views, 1, 1)
    fy = intrinsics[:, 1, 1].view(num_views, 1, 1)
    cx = intrinsics[:, 0, 2].view(num_views, 1, 1)
    cy = intrinsics[:, 1, 2].view(num_views, 1, 1)

    v_range = torch.arange(height, device=device)
    u_range = torch.arange(width, device=device)

    v, u = torch.meshgrid(v_range, u_range, indexing="ij")

    x = z * (u - cx) / fx
    y = z * (v - cy) / fy

    # flatten for fast matrix multiplication
    cam_points = torch.stack([x, y, z], dim=-1).view(num_views, -1, 3)

    # find the camera centers in the world coordinate frame
    # rotation matrix is orthogonal so it's transpose it
    # it's inverse
    cam_rot = extrinsics[:, :3, :3]
    cam_transl = extrinsics[:, :3, 3]

    world_points = (cam_points - cam_transl.unsqueeze(1)) @ cam_rot

    oriented_extrinsics, orientation_matrix = orient(
        cam_rot.unsqueeze(0), cam_transl.unsqueeze(0)
    )
    linear = orientation_matrix[0, :3, :3]
    translation = orientation_matrix[0, :3, 3]

    oriented_points = world_points @ linear.T.unsqueeze(0) + translation.view(1, 1, -1)

    return oriented_points.view(num_views, height, width, 3), oriented_extrinsics[0]


def extract_module(state_dict: Dict[str, torch.Tensor], name: str):
    return {
        key.removeprefix(name + "."): value
        for key, value in state_dict.items()
        if key.startswith(name)
    }
