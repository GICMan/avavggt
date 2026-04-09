import argparse
import csv
import html
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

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
        description="Build an HTML grid with one AVA-256 frame per camera."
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
    parser.add_argument(
        "--frame-id",
        help="Frame id to use. Defaults to the middle frame in frame_list.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/camera_grid",
        help="Directory for extracted frames and HTML",
    )
    parser.add_argument(
        "--size", default="4TB", choices=["4TB", "8TB", "16TB", "32TB"]
    )
    return parser.parse_args()


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url) as response:
        return response.read().decode("utf-8")


def fetch_json(url: str) -> dict:
    return json.loads(fetch_text(url))


def camera_asset_name(camera_id: str) -> str:
    return camera_id if camera_id.startswith("cam") else f"cam{camera_id}"


def load_capture(captures_file: Path, capture_index: int) -> Capture:
    rows = list(csv.DictReader(captures_file.read_text().splitlines()))
    if capture_index < 0 or capture_index >= len(rows):
        raise IndexError(
            f"Capture index {capture_index} is out of range for {captures_file} ({len(rows)} rows)"
        )
    row = rows[capture_index]
    return Capture(mcd=row["mcd"], sid=row["sid"], mct=row["mct"])


def load_camera_ids(capture: Capture, size: str) -> list[str]:
    calibration = fetch_json(capture.decoder_url(size, "camera_calibration.json"))
    return sorted(item["cameraId"] for item in calibration["KRT"])


def load_frame_ids(capture: Capture, size: str) -> list[str]:
    rows = fetch_text(capture.decoder_url(size, "frame_list.csv")).splitlines()
    reader = csv.DictReader(rows)
    return [f"{int(row['frame_id']):06d}" for row in reader]


def pick_frame_id(frame_ids: list[str], frame_id: str | None) -> str:
    if not frame_ids:
        raise ValueError("No frames found in frame_list.csv")
    if frame_id is None:
        return frame_ids[len(frame_ids) // 2]
    frame_id = f"{int(frame_id):06d}"
    if frame_id not in set(frame_ids):
        raise ValueError(f"Frame {frame_id} is not present in frame_list.csv")
    return frame_id


def fetch_frame(
    capture: Capture, size: str, camera_id: str, frame_id: str, destination: Path
) -> Path:
    camera_name = camera_asset_name(camera_id)
    if destination.exists():
        return destination

    zip_url = capture.decoder_url(size, f"image/{camera_name}.zip")
    member = f"{camera_name}/{frame_id}.avif"
    with urllib.request.urlopen(zip_url) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
        data = archive.read(member)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return destination


def write_html(
    output_dir: Path,
    capture: Capture,
    frame_id: str,
    frame_paths: list[tuple[str, Path]],
) -> Path:
    cards = "\n".join(
        (
            '<figure class="card">'
            f'<img src="{html.escape(path.relative_to(output_dir).as_posix())}" alt="{html.escape(camera_id)}">'
            f"<figcaption>{html.escape(camera_id)}</figcaption>"
            "</figure>"
        )
        for camera_id, path in frame_paths
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(capture.folder)} {html.escape(frame_id)}</title>
  <style>
    body {{
      margin: 0;
      padding: 24px;
      color: #1e1a16;
      background:
        radial-gradient(circle at top, rgba(191, 145, 74, 0.2), transparent 30%),
        linear-gradient(180deg, #f8f5ef 0%, #efe7da 100%);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    h1, p {{ margin: 0 0 12px; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
      gap: 16px;
      margin-top: 20px;
    }}
    .card {{
      margin: 0;
      padding: 12px;
      border-radius: 14px;
      border: 1px solid rgba(30, 26, 22, 0.12);
      background: rgba(255, 255, 255, 0.75);
      box-shadow: 0 10px 30px rgba(30, 26, 22, 0.08);
    }}
    img {{
      width: 100%;
      display: block;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      border-radius: 10px;
      background: #ddd6ca;
    }}
    figcaption {{
      margin-top: 10px;
      font-size: 14px;
    }}
  </style>
</head>
<body>
  <h1>{html.escape(capture.folder)}</h1>
  <p>Subject: {html.escape(capture.sid)} | Frame: {html.escape(frame_id)} | Cameras: {len(frame_paths)}</p>
  <section class="grid">{cards}</section>
</body>
</html>
"""
    html_path = output_dir / "index.html"
    html_path.write_text(page, encoding="utf-8")
    return html_path


def main() -> None:
    args = parse_args()
    capture = load_capture(Path(args.captures_file), args.capture_index)
    output_dir = Path(args.output_dir) / capture.folder

    frame_ids = load_frame_ids(capture, args.size)
    frame_id = pick_frame_id(frame_ids, args.frame_id)
    camera_ids = load_camera_ids(capture, args.size)
    frame_paths = []

    for camera_id in camera_ids:
        destination = (
            output_dir / "frames" / f"{camera_asset_name(camera_id)}_{frame_id}.avif"
        )
        frame_paths.append(
            (
                camera_id,
                fetch_frame(capture, args.size, camera_id, frame_id, destination),
            )
        )

    print(write_html(output_dir, capture, frame_id, frame_paths))


if __name__ == "__main__":
    main()
