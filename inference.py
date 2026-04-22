import argparse
import time

from pathlib import Path

import torch
import viser
import viser.transforms as transforms

from dataloader import AvaDataset
from model import AvaVGGT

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


def main():
    args = parse_args()
    server = viser.ViserServer(port=8081)
    dataset = AvaDataset(args.dataset)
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
    intrinsics = out.intrinsics.squeeze(0)

    for i, w2c in enumerate(sample.input_w2cs):
        c2w_transf = transforms.SE3.from_matrix(w2c.numpy()).inverse()
        fx = sample.input_intrin[i, 0, 0]
        fov = torch.arctan((IMAGE_SIZE / 2) / fx) * 2
        server.scene.add_camera_frustum(
            f"/inputs/{i}/cam",
            position=c2w_transf.translation(),
            fov=fov.item(),
            aspect=1,
            scale=0.1,
            wxyz=c2w_transf.rotation().wxyz,
        )

    for i, w2c in enumerate(extrinsics.squeeze(0)):
        transform = viser.transforms.SE3.from_matrix(w2c.cpu().numpy()).inverse()
        point_map = point_cloud[0, i]
        flat_point_map = point_map.flatten(end_dim=1)
        point_colors = torch.full((flat_point_map.shape[0], 3), 50, dtype=torch.uint8)
        point_colors[:, 1] = 255
        fx = intrinsics[i, 0, 0]
        fov = torch.arctan((IMAGE_SIZE / 2) / fx) * 2
        server.scene.add_point_cloud(
            f"head/{i}",
            points=flat_point_map.cpu().numpy(),
            colors=point_colors.numpy(),
            point_shape="circle",
            point_size=0.001,
        )
        server.scene.add_camera_frustum(
            f"/outputs/{i}/cam",
            wxyz=transform.rotation().wxyz,
            position=transform.translation(),
            fov=fov.item(),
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
