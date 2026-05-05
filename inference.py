import argparse

from pathlib import Path
from build_dataset import Sample, Capture

import gsplat.rendering as rendering
import torch
import viser
import viser.transforms as transforms
import nerfview

from dataloader import AvaDataset
from model import AvaVGGT, SH_BASES

IMAGE_SIZE = 518


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run feed-forward Gaussian inference"
        " on one dataset sample and view it in viser."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=False,
        default=Path("./dataset/val"),
        help="Path to dataset directory containing .npy shards",
    )

    parser.add_argument(
        "--item",
        type=int,
        required=False,
        default=0,
        help="Index of sample in dataset",
    )

    return parser.parse_args()


def inference_model(model, dataset, item, device):
    sample = dataset[item]

    with torch.no_grad():
        model.eval()
        out = model(
            sample.input_imgs.unsqueeze(0).to(device),
            sample.input_w2cs.unsqueeze(0).to(device),
            sample.input_intrin.unsqueeze(0).to(device),
        )

    return out


def main():
    args = parse_args()
    server = viser.ViserServer(port=8081)
    dataset = AvaDataset(args.dataset)
    # sample = dataset[args.item]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AvaVGGT()
    checkpoint = torch.load("./checkpoints/checkpoint_last.pt")
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    agg_params = sum(p.numel() for p in model.aggregator.parameters())
    cam_params = sum(p.numel() for p in model.camera_head.parameters())
    depth_params = sum(p.numel() for p in model.depth_head.parameters())
    print(total_params)
    print(total_params - agg_params - cam_params - depth_params)

    out = inference_model(model, dataset, args.item, device)

    # point_cloud = out.point_map
    # extrinsics = out.extrinsics
    # intrinsics = out.intrinsics.squeeze(0)
    # gs_viewmats = torch.eye(4, device=device, dtype=out.extrinsics.dtype).repeat(
    #     1, out.extrinsics.shape[1], 1, 1
    # )
    # gs_viewmats[..., :3, :] = out.extrinsics
    #
    # for i, w2c in enumerate(sample.input_w2cs):
    #     c2w_transf = transforms.SE3.from_matrix(w2c.numpy()).inverse()
    #     fx = sample.input_intrin[i, 0, 0]
    #     fov = torch.arctan((IMAGE_SIZE / 2) / fx) * 2
    #     server.scene.add_camera_frustum(
    #         f"/inputs/{i}/cam",
    #         position=c2w_transf.translation(),
    #         fov=fov.item(),
    #         aspect=1,
    #         scale=0.1,
    #         wxyz=c2w_transf.rotation().wxyz,
    #     )
    #
    # for i, w2c in enumerate(extrinsics.squeeze(0)):
    #     transform = viser.transforms.SE3.from_matrix(w2c.cpu().numpy()).inverse()
    #     point_map = point_cloud[0, i]
    #     flat_point_map = point_map.flatten(end_dim=1)
    #     point_colors = torch.full((flat_point_map.shape[0], 3), 50, dtype=torch.uint8)
    #     point_colors[:, 1] = 255
    #     fx = intrinsics[i, 0, 0]
    #     fov = torch.arctan((IMAGE_SIZE / 2) / fx) * 2
    #     server.scene.add_point_cloud(
    #         f"head/{i}",
    #         points=flat_point_map.cpu().numpy(),
    #         colors=point_colors.numpy(),
    #         point_shape="circle",
    #         point_size=0.001,
    #     )
    #     server.scene.add_camera_frustum(
    #         f"/outputs/{i}/cam",
    #         wxyz=transform.rotation().wxyz,
    #         position=transform.translation(),
    #         fov=fov.item(),
    #         aspect=1,
    #         scale=0.1,
    #         color=(50, 50, 255),
    #     )

    @torch.no_grad()
    def render_fn(
        camera_state: "nerfview.CameraState",
        render_tab_state: "nerfview.RenderTabState",
    ):
        nonlocal out
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height

        c2w = torch.from_numpy(camera_state.c2w).to(
            device=device, dtype=out.extrinsics.dtype
        )
        w2c = torch.linalg.inv(c2w)
        intrin = torch.from_numpy(camera_state.get_K((width, height))).to(
            device=device, dtype=out.intrinsics.dtype
        )

        render_colors, _, _ = rendering.rasterization(
            means=out.means,
            quats=out.rotations,
            scales=out.scales,
            opacities=out.opacities.squeeze(-1),
            colors=out.sh_coeffs.view(1, -1, SH_BASES, 3),
            viewmats=w2c.unsqueeze(0).unsqueeze(0),
            Ks=intrin.unsqueeze(0).unsqueeze(0),
            width=width,
            height=height,
            sh_degree=2,
            packed=False,
            render_mode="RGB",
        )

        return render_colors[0, 0, ..., :3].clamp(0, 1).cpu().numpy()

    number_inp = server.gui.add_number(
        label="item", initial_value=args.item, min=0, max=25
    )

    @number_inp.on_update
    def _(_) -> None:
        nonlocal out
        out = inference_model(model, dataset, number_inp.value, device)

    nerfview.Viewer(server, render_fn=render_fn, mode="rendering")
    server.sleep_forever()


if __name__ == "__main__":
    main()
