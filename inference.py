import argparse
import time

from pathlib import Path
from build_dataset import Sample, Capture
from util import orient

import torch
import numpy as np
import viser
import viser.transforms as transforms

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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AvaVGGT().to(device)
    model.load_backbone("./models/vggt.pt", device)

    # imgs have shape N, H, W, 3
    imgs = torch.from_numpy(sample.input_imgs)
    imgs = imgs.permute(0, 3, 1, 2).unsqueeze(0).to(device) / 255.0
    with torch.no_grad():
        point_cloud, extrinsics = model(imgs)

    for i in range(6):
        # inverse, because the extrinsic matrix is given as cam FROM world
        transform = viser.transforms.SE3.from_matrix(
            extrinsics[0, i].cpu().numpy()
        ).inverse()
        point_map = point_cloud[0, i]
        flat_point_map = point_map.flatten(end_dim=1)
        server.scene.add_point_cloud(
            f"head/{i}",
            points=flat_point_map.cpu().numpy(),
            colors=torch.tensor([50, 255, 50]).unsqueeze(0).expand(518 * 518, -1),
            point_shape="circle",
            point_size=0.001,
        )
        server.scene.add_camera_frustum(
            f"/outputs/{i}/cam",
            wxyz=transform.rotation().wxyz,
            position=transform.translation(),
            fov=1,
            aspect=1,
            scale=0.1,
            color=(50, 50, 255),
        )

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
