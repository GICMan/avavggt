import argparse
import time

from pathlib import Path

import torch
import torch.nn.functional as functional
import viser
import viser.transforms as transforms

from dataloader import AvaDataset
from model import AvaVGGT
from build_dataset import Sample, Capture

IMAGE_SIZE = 518


def align_sample(w2c_pred, w2c_sample):
    if w2c_pred.ndim != 4 or w2c_pred.shape[-2:] != (3, 4):
        raise ValueError(
            f"Expected w2c_pred with shape (B, 6, 3, 4), got {w2c_pred.shape}"
        )
    if w2c_sample.ndim != 4 or w2c_sample.shape[-2:] != (3, 4):
        raise ValueError(
            f"Expected w2c_sample with shape (B, N, 3, 4), got {w2c_sample.shape}"
        )
    if w2c_pred.shape[0] != w2c_sample.shape[0]:
        raise ValueError("w2c_pred and w2c_sample must have matching batch size")
    if w2c_pred.shape[1] != 6:
        raise ValueError(f"Expected 6 predicted cameras, got {w2c_pred.shape[1]}")
    if w2c_sample.shape[1] < 6:
        raise ValueError(
            f"Expected at least 6 sample cameras for alignment, got {w2c_sample.shape[1]}"
        )

    def camera_centers(w2c: torch.Tensor) -> torch.Tensor:
        rot = w2c[..., :3]
        transl = w2c[..., 3]
        return -(rot.transpose(-1, -2) @ transl.unsqueeze(-1)).squeeze(-1)

    pred_centers = camera_centers(w2c_pred)
    sample_centers = camera_centers(w2c_sample[:, :6])

    sample_centroid = sample_centers.mean(dim=1, keepdim=True)
    pred_centroid = pred_centers.mean(dim=1, keepdim=True)

    sample_centered = sample_centers - sample_centroid
    pred_centered = pred_centers - pred_centroid

    covariance = sample_centered.transpose(-1, -2) @ pred_centered
    u, _, v_t = torch.linalg.svd(covariance)

    reflection_fix = (
        torch.eye(3, device=w2c_sample.device, dtype=w2c_sample.dtype)
        .expand(w2c_sample.shape[0], -1, -1)
        .clone()
    )
    reflection_fix[:, -1, -1] = torch.sign(
        torch.linalg.det(v_t.transpose(-1, -2) @ u.transpose(-1, -2))
    )

    align_rot = v_t.transpose(-1, -2) @ reflection_fix @ u.transpose(-1, -2)
    aligned_sample = (align_rot @ sample_centered.transpose(-1, -2)).transpose(-1, -2)
    scale = (pred_centered * aligned_sample).sum(
        dim=(-1, -2)
    ) / aligned_sample.square().sum(dim=(-1, -2)).clamp_min(
        torch.finfo(w2c_sample.dtype).eps
    )
    align_transl = pred_centroid.squeeze(1) - scale[:, None] * (
        align_rot @ sample_centroid.transpose(-1, -2)
    ).squeeze(-1)

    sample_rot = w2c_sample[..., :3]
    sample_transl = w2c_sample[..., 3]

    aligned_rot = sample_rot @ align_rot.transpose(-1, -2)[:, None, :, :]
    aligned_transl = scale[:, None, None] * sample_transl - (
        aligned_rot @ align_transl[:, None, :, None]
    ).squeeze(-1)

    return torch.cat([aligned_rot, aligned_transl.unsqueeze(-1)], dim=-1)


def _colorize_point_cloud(
    point_cloud: torch.Tensor, input_imgs: torch.Tensor
) -> torch.Tensor:
    if point_cloud.ndim != 5 or point_cloud.shape[-1] != 3:
        raise ValueError(
            "Expected point_cloud with shape (B, N, H, W, 3), "
            f"got {point_cloud.shape}"
        )
    if input_imgs.ndim != 5:
        raise ValueError(
            f"Expected input_imgs with shape (B, N, 3, H, W), got {input_imgs.shape}"
        )
    if point_cloud.shape[:2] != input_imgs.shape[:2]:
        raise ValueError(
            "point_cloud and input_imgs must have matching batch/view dims"
        )

    batch_size, num_views, height, width, _ = point_cloud.shape

    resized = functional.interpolate(
        input_imgs.reshape(batch_size * num_views, *input_imgs.shape[-3:]),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return resized.permute(0, 2, 3, 1).reshape(batch_size, num_views, height, width, 3)


def render_projected_images(
    point_cloud: torch.Tensor,
    point_colors: torch.Tensor,
    w2cs: torch.Tensor,
    intrinsics: torch.Tensor,
) -> list[list[torch.Tensor]]:
    batch_size = point_cloud.shape[0]
    _, num_cams, _, _ = w2cs.shape
    rendered_batches = []

    for batch_idx in range(batch_size):
        world_points = point_cloud[batch_idx].reshape(-1, 3)
        colors = point_colors[batch_idx].reshape(-1, 3)
        camera_renders = []

        for cam_idx in range(num_cams):
            w2c = w2cs[batch_idx, cam_idx]
            intrin = intrinsics[batch_idx, cam_idx]

            width = IMAGE_SIZE
            height = IMAGE_SIZE

            cam_points = world_points @ w2c[:, :3].transpose(-1, -2) + w2c[:, 3]
            depth = cam_points[:, 2]
            valid_depth = depth > 0
            if not valid_depth.any():
                camera_renders.append(
                    torch.zeros((height, width, 3), dtype=colors.dtype)
                )
                continue

            cam_points = cam_points[valid_depth]
            depth = depth[valid_depth]
            colors_valid = colors[valid_depth]

            fx = intrin[0, 0]
            fy = intrin[1, 1]
            cx = intrin[0, 2]
            cy = intrin[1, 2]

            u = torch.round(fx * cam_points[:, 0] / depth + cx).to(torch.long)
            v = torch.round(fy * cam_points[:, 1] / depth + cy).to(torch.long)

            in_frame = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            if not in_frame.any():
                camera_renders.append(
                    torch.zeros((height, width, 3), dtype=colors.dtype)
                )
                continue

            u = u[in_frame]
            v = v[in_frame]
            depth = depth[in_frame]
            colors_valid = colors_valid[in_frame]

            pixel_idx = v * width + u
            order = torch.argsort(depth)
            pixel_idx = pixel_idx[order]
            colors_valid = colors_valid[order]

            keep = torch.ones_like(pixel_idx, dtype=torch.bool)
            keep[1:] = pixel_idx[1:] != pixel_idx[:-1]

            image = torch.zeros((height * width, 3), dtype=colors.dtype)
            image[pixel_idx[keep]] = colors_valid[keep]
            camera_renders.append(image.view(height, width, 3))

        rendered_batches.append(camera_renders)

    return rendered_batches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run feed-forward Gaussian inference"
        " on one dataset sample and view it in viser."
    )

    parser.add_argument(
        "--item",
        type=int,
        required=False,
        default=0,
        help="Index of sample in shard",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    server = viser.ViserServer(port=8081)

    dataset = AvaDataset(Path("./dataset/val"))

    sample = dataset[args.item]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AvaVGGT()
    model.load_backbone("./models/vggt.pt")
    model.to(device)

    with torch.no_grad():
        model.eval()
        out = model(
            sample.input_imgs.unsqueeze(0).to(device),
            sample.input_w2cs.unsqueeze(0).to(device),
            sample.input_intrin.unsqueeze(0).to(device),
        )

        point_cloud = out.point_map
        extrinsics = out.extrinsics
        intrinsics = out.intrinsics

        point_colors = _colorize_point_cloud(
            point_cloud.cpu(),
            sample.input_imgs.unsqueeze(0),
        )
        intrinsics = intrinsics.squeeze(0)

    for i, w2c in enumerate(extrinsics.squeeze(0)):
        c2w_transf = transforms.SE3.from_matrix(w2c.cpu().numpy()).inverse()

        intrin = intrinsics[i]

        fx = intrin[0, 0]
        width = IMAGE_SIZE // 3
        fov = torch.arctan((width / 2) / fx) * 2

        server.scene.add_camera_frustum(
            f"/pred/{i}/cam",
            position=c2w_transf.translation(),
            fov=fov.item(),
            aspect=0.65,
            scale=0.1,
            color=(200, 50, 100),
            wxyz=c2w_transf.rotation().wxyz,
        )

    for i in range(6):
        print("Sample:", sample.input_intrin[i])
        print("Pred:", intrinsics[i])

    aligned_w2c = align_sample(
        extrinsics,
        torch.cat([sample.input_w2cs, sample.aux_w2cs], dim=0).unsqueeze(0).to(device),
    )

    aligned_intrin = torch.cat([sample.input_intrin, sample.aux_intrin], dim=0)
    aligned_imgs = torch.cat([sample.input_imgs, sample.aux_imgs], dim=0)
    rendered = render_projected_images(
        point_cloud.cpu(),
        point_colors,
        aligned_w2c.cpu(),
        aligned_intrin.unsqueeze(0),
    )[0]

    for i, w2c in enumerate(aligned_w2c.squeeze(0)):
        c2w_transf = transforms.SE3.from_matrix(w2c.cpu().numpy()).inverse()

        intrin = aligned_intrin[i]

        fx = intrin[0, 0]
        width = IMAGE_SIZE
        fov = torch.arctan((width / 2) / fx) * 2

        server.scene.add_camera_frustum(
            f"/aligned/{i}/cam",
            position=c2w_transf.translation(),
            fov=fov.item(),
            aspect=0.65,
            scale=0.1,
            color=(50, 50, 255),
            wxyz=c2w_transf.rotation().wxyz,
        )
        server.scene.add_image(
            f"/aligned/{i}/render",
            image=rendered[i].clamp(0, 1).numpy(),
            position=c2w_transf.translation(),
            wxyz=c2w_transf.rotation().wxyz,
            render_width=rendered[i].shape[1] * 0.001,
            render_height=rendered[i].shape[0] * 0.001,
        )
        server.scene.add_image(
            f"/aligned/{i}/gt",
            image=aligned_imgs[i].permute(1, 2, 0).numpy(),
            position=c2w_transf.translation(),
            wxyz=c2w_transf.rotation().wxyz,
            render_width=rendered[i].shape[1] * 0.001,
            render_height=rendered[i].shape[0] * 0.001,
        )

    print(point_cloud.shape)
    points = point_cloud.flatten(start_dim=0, end_dim=3)
    print(points.shape)
    colors = torch.full_like(points, 40, dtype=torch.int)
    server.scene.add_point_cloud(
        "point_cloud",
        points=points.cpu().numpy(),
        colors=colors.cpu().numpy(),
        point_shape="circle",
        point_size=0.001,
    )

    #
    # @torch.no_grad()
    # def render_fn(
    #     camera_state: nerfview.CameraState,
    #     render_tab_state: nerfview.RenderTabState,
    # ):
    #     if render_tab_state.preview_render:
    #         width = render_tab_state.render_width
    #         height = render_tab_state.render_height
    #     else:
    #         width = render_tab_state.viewer_width
    #         height = render_tab_state.viewer_height
    #
    #     c2w = torch.from_numpy(camera_state.c2w).float().to(dev_b)
    #     w2c = c2w.inverse()
    #
    #     intrinsics = (
    #         torch.from_numpy(camera_state.get_K((width, height))).float().to(dev_b)
    #     )
    #
    #     (
    #         render_colors,
    #         _,
    #         _,
    #     ) = rendering.rasterization(
    #         means=gs_params["means"],
    #         quats=gs_params["rotations"],
    #         scales=gs_params["scales"],
    #         opacities=gs_params["opacities"].squeeze(-1),
    #         colors=gs_params["sh_coeffs"].view(1, 1, -1, 9, 3),
    #         viewmats=w2c.unsqueeze(0).unsqueeze(0),
    #         Ks=intrinsics.unsqueeze(0).unsqueeze(0),
    #         width=width,
    #         height=height,
    #         sh_degree=2,
    #         packed=False,
    #         render_mode="RGB",
    #     )
    #
    #     return render_colors[0, 0, ..., 0:3].clamp(0, 1).cpu().numpy()
    #
    # nerfview.Viewer(server, render_fn=render_fn, mode="rendering")
    #
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
