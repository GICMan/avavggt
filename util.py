from typing import Tuple

import torch


def orient(
    cam_rot: torch.Tensor,
    cam_transl: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Given a batch of world-to-camera transforms, orient them assuming the
    first six cameras are arranged in the standard semi-circle. It applies
    Kabsch's algorithm independently to each batch element and returns
    world-to-camera transforms in the oriented world frame.

    Args:
        cam_rot: world-to-camera rotation matrices with shape (B, N, 3, 3)
        cam_transl: world-to-camera translation vectors with shape (B, N, 3)
        return_matrix: when True, also return the 4x4 similarity transform
            that maps points from the original world frame into the oriented
            world frame.

    Returns:
        Oriented world-to-camera extrinsics with shape (B, N, 3, 4).
        Returns a tensor with shape
        (B, 4, 4) whose upper-left 3x3 block is the scaled orientation matrix
        and whose final column is the orientation translation.
    """
    if cam_rot.ndim != 4 or cam_rot.shape[-2:] != (3, 3):
        raise ValueError(
            f"Expected cam_rot with shape (B, N, 3, 3), got {cam_rot.shape}"
        )
    if cam_transl.ndim != 3 or cam_transl.shape[-1] != 3:
        raise ValueError(
            f"Expected cam_transl with shape (B, N, 3), got {cam_transl.shape}"
        )
    if cam_rot.shape[:2] != cam_transl.shape[:2]:
        raise ValueError(
            "cam_rot and cam_transl must have matching batch and view dimensions"
        )

    device = cam_rot.device
    B, N, _, _ = cam_rot.shape
    if N < 6:
        raise ValueError(f"Expected at least 6 views to orient cameras, got {N}")

    cam_centers = -(cam_rot.transpose(-1, -2) @ cam_transl.unsqueeze(-1)).squeeze(-1)

    src_pos = torch.stack(
        [
            cam_centers[:, 0],
            cam_centers[:, 5],
            (cam_centers[:, 2] + cam_centers[:, 3]) / 2,
        ],
        dim=1,
    )

    dst_pos = torch.tensor(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0]],
        device=device,
        dtype=cam_centers.dtype,
    ).expand(B, -1, -1)

    src_centroid = src_pos.mean(dim=1, keepdim=True)
    src_centered = src_pos - src_centroid

    dst_centroid = dst_pos.mean(dim=1, keepdim=True)
    dst_centered = dst_pos - dst_centroid

    covar = src_centered.transpose(-1, -2) @ dst_centered

    u, _, v_t = torch.linalg.svd(covar)

    diag = (
        torch.eye(3, device=device, dtype=cam_centers.dtype).expand(B, -1, -1).clone()
    )

    diag[:, 2, 2] = torch.sign(torch.linalg.det(u @ v_t))

    orient_rot = v_t.transpose(-1, -2) @ diag @ u.transpose(-1, -2)
    aligned_src = (orient_rot @ src_centered.transpose(-1, -2)).transpose(-1, -2)

    # least squared estimator for scale
    scale = (dst_centered * aligned_src).sum(dim=(-1, -2)) / aligned_src.square().sum(
        dim=(-1, -2)
    ).clamp_min(torch.finfo(cam_rot.dtype).eps)

    orient_transl = dst_centroid.squeeze(1) - scale[:, None] * (
        orient_rot @ src_centroid.transpose(-1, -2)
    ).squeeze(-1)

    oriented_rot = cam_rot @ orient_rot.transpose(-1, -2)[:, None, :, :]
    oriented_transl = scale[:, None, None] * cam_transl - (
        oriented_rot @ orient_transl[:, None, :, None]
    ).squeeze(-1)

    oriented_cams = torch.cat([oriented_rot, oriented_transl.unsqueeze(-1)], dim=-1)

    orientation_matrix = (
        torch.eye(4, device=device, dtype=cam_rot.dtype).expand(B, -1, -1).clone()
    )
    orientation_matrix[:, :3, :3] = scale[:, None, None] * orient_rot
    orientation_matrix[:, :3, 3] = orient_transl

    return oriented_cams, orientation_matrix
