from model import IMG_SIZE
import argparse
import time

from pathlib import Path
from build_dataset import Sample, Capture
from util import orient

import torch
import numpy as np
import viser
import viser.transforms as transforms
import nerfview
import gsplat.rendering as rendering

from model import AvaVGGT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run feed-forward Gaussian inference"
        " on one dataset sample and view it in viser."
    )

    parser.add_argument(
        "--shard",
        type=Path,
        required=True,
        help="Path to saved .npy shard file created from dataset builder",
    )

    parser.add_argument(
        "--index",
        type=int,
        required=False,
        default=0,
        help="Index of sample in shard",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    server = viser.ViserServer(port=8081)

    shard = np.load(args.shard, allow_pickle=True)
    sample: Sample = shard[args.index].item()

    c2ws = torch.from_numpy(sample.input_c2ws).to(torch.float32)
    c2w_rot = c2ws[:, :3, :3]
    c2w_transl = c2ws[:, :3, 3]

    w2c_rot = c2w_rot.transpose(-1, -2)
    w2c_transl = (-w2c_rot @ c2w_transl.unsqueeze(-1)).squeeze(-1)

    w2c_oriented, _ = orient(
        w2c_rot.unsqueeze(0),
        w2c_transl.unsqueeze(0),
    )

    for i in range(6):
        c2w_transf = transforms.SE3.from_matrix(w2c_oriented[0, i].numpy()).inverse()
        server.scene.add_camera_frustum(
            f"/inputs/{i}/cam",
            position=c2w_transf.translation(),
            fov=1,
            aspect=1,
            scale=0.1,
            wxyz=c2w_transf.rotation().wxyz,
        )
        server.scene.add_image(
            f"/inputs/{i}/image",
            image=sample.input_imgs[i],
            position=c2w_transf.translation(),
            wxyz=c2w_transf.rotation().wxyz,
            render_width=IMG_SIZE * 0.001,
            render_height=IMG_SIZE * 0.001,
        )

    # device = "cuda" if torch.cuda.is_available() else "cpu"
    dev_a = torch.device("cuda", 0)
    dev_b = torch.device("cuda", 1)
    model = AvaVGGT(dev_a, dev_b)
    checkpoint = torch.load("./checkpoints/checkpoint_last.pt")
    model.load_state_dict(checkpoint["model"])
    # model.load_backbone("./models/vggt.pt", device)

    # imgs have shape N, H, W, 3
    imgs = torch.from_numpy(sample.input_imgs)
    imgs = imgs.permute(0, 3, 1, 2).unsqueeze(0).to(dev_a) / 255.0
    with torch.no_grad():
        gs_params = model(imgs)

    # for param, val in gs_params.items():
    #     print(f"Mean {param}: {val.mean()}")

    for i in range(6):
        # inverse, because the extrinsic matrix is given as cam FROM world
        transform = viser.transforms.SE3.from_matrix(
            gs_params["extrinsics"][0, i].cpu().numpy()
        ).inverse()
        server.scene.add_camera_frustum(
            f"/outputs/{i}/cam",
            wxyz=transform.rotation().wxyz,
            position=transform.translation(),
            fov=1,
            aspect=1,
            scale=0.1,
            color=(50, 50, 255),
        )

    @torch.no_grad()
    def render_fn(
        camera_state: nerfview.CameraState,
        render_tab_state: nerfview.RenderTabState,
    ):
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height

        c2w = torch.from_numpy(camera_state.c2w).float().to(dev_b)
        w2c = c2w.inverse()

        intrinsics = (
            torch.from_numpy(camera_state.get_K((width, height))).float().to(dev_b)
        )

        (
            render_colors,
            _,
            _,
        ) = rendering.rasterization(
            means=gs_params["means"],
            quats=gs_params["rotations"],
            scales=gs_params["scales"],
            opacities=gs_params["opacities"].squeeze(-1),
            colors=gs_params["sh_coeffs"].view(1, 1, -1, 9, 3),
            viewmats=w2c.unsqueeze(0).unsqueeze(0),
            Ks=intrinsics.unsqueeze(0).unsqueeze(0),
            width=width,
            height=height,
            sh_degree=2,
            packed=False,
            render_mode="RGB",
        )

        return render_colors[0, 0, ..., 0:3].clamp(0, 1).cpu().numpy()

    nerfview.Viewer(server, render_fn=render_fn, mode="rendering")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
