"""Download a curated 30-scene Hypersim subset, keeping only the modalities relevant to gconbench.

Hypersim ships each scene as a 1-20 GB zip with 15+ HDF5 modalities per frame plus JPEG previews
and bump-mapped normals. For benchmark use we drop the previews and the geometry-redundant
modalities, retaining the photometric decomposition (color, diffuse_reflectance,
diffuse_illumination, residual) plus core geometry GT (depth_meters, normal_cam) and segmentation
(semantic, semantic_instance), plus per-camera keyframes and scene-level metadata.

Streams zip headers via HTTP Range so only kept entries are downloaded. A ``.downloaded``
sentinel inside each scene dir makes reruns no-ops.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import requests
from loguru import logger
from tqdm import tqdm

from gconbench.utils.paths import data_root, relative_path_problem

BASE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/"

SCENES = [
    "ai_001_001",
    "ai_001_002",
    "ai_001_003",
    "ai_006_001",
    "ai_006_002",
    "ai_006_003",
    "ai_011_001",
    "ai_011_003",
    "ai_011_004",
    "ai_016_001",
    "ai_016_002",
    "ai_016_003",
    "ai_021_001",
    "ai_021_002",
    "ai_021_003",
    "ai_026_001",
    "ai_026_002",
    "ai_026_003",
    "ai_031_001",
    "ai_031_003",
    "ai_031_004",
    "ai_036_001",
    "ai_036_002",
    "ai_036_003",
    "ai_041_001",
    "ai_041_002",
    "ai_041_003",
    "ai_046_001",
    "ai_046_002",
    "ai_046_003",
]

KEEP_SUFFIXES = (
    ".color.hdf5",
    ".diffuse_illumination.hdf5",
    ".diffuse_reflectance.hdf5",
    ".residual.hdf5",
    ".depth_meters.hdf5",
    ".normal_cam.hdf5",
    ".semantic.hdf5",
    ".semantic_instance.hdf5",
)

KEEP_BASENAMES = {
    "camera_keyframe_positions.hdf5",
    "camera_keyframe_orientations.hdf5",
    "metadata_camera.csv",
    "metadata_cameras.csv",
    "metadata_scene.csv",
}


class WebFile:
    """File-like adapter using HTTP Range requests for random access."""

    def __init__(self, url: str, session: requests.Session) -> None:
        r = session.head(url)
        r.raise_for_status()
        self.size = int(r.headers["content-length"])
        self.url = url
        self.session = session
        self.offset = 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.offset

    def seek(self, off: int, whence: int = 0) -> int:
        if whence == 0:
            self.offset = off
        elif whence == 1:
            self.offset = min(self.offset + off, self.size)
        elif whence == 2:
            self.offset = max(0, self.size + off)
        return self.offset

    def read(self, n: int | None = None) -> bytes:
        remaining = self.size - self.offset
        n = remaining if n is None else min(n, remaining)
        if n <= 0:
            return b""
        end = self.offset + n - 1
        with self.session.get(self.url, headers={"Range": f"bytes={self.offset}-{end}"}) as r:
            r.raise_for_status()
            data = r.content
        self.offset += len(data)
        return data


def matches(filename: str) -> bool:
    if filename.endswith(KEEP_SUFFIXES):
        return True
    return filename.rsplit("/", 1)[-1] in KEEP_BASENAMES


def download_scene(
    scene: str, target_root: Path, session: requests.Session, force: bool = False
) -> None:
    if not re.fullmatch(r"ai_[0-9]{3}_[0-9]{3}", scene):
        raise ValueError(f"Unexpected Hypersim scene name {scene!r}")
    sentinel = target_root / scene / ".downloaded"
    if sentinel.exists() and not force:
        logger.info(f"already downloaded: {scene}")
        return

    url = BASE_URL + scene + ".zip"
    f = WebFile(url, session)
    z = zipfile.ZipFile(f)
    entries = [e for e in z.infolist() if not e.is_dir() and matches(e.filename)]
    if not entries:
        raise ValueError(f"No supported files in {scene}.zip")
    for entry in entries:
        if relative_path_problem(entry.filename) or not entry.filename.startswith(scene + "/"):
            raise ValueError(f"Unexpected path in {scene}.zip: {entry.filename!r}")
    bytes_target = sum(e.file_size for e in entries)
    logger.info(
        f"{scene}: zip={f.size / 1e9:.2f} GB, keeping {len(entries)}/{len(z.infolist())} entries = {bytes_target / 1e9:.2f} GB"
    )

    with tqdm(total=bytes_target, unit="B", unit_scale=True, desc=scene) as bar:
        for entry in entries:
            path = target_root / entry.filename
            if path.is_file() and path.stat().st_size == entry.file_size and not force:
                bar.update(entry.file_size)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".part")
            with z.open(entry) as src, temp.open("wb") as dst:
                while True:
                    chunk = src.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                    bar.update(len(chunk))
            temp.replace(path)

    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("ok\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="*", help="override the default scene list")
    parser.add_argument(
        "--scenes-from",
        type=Path,
        help='read the scene list from a tranche json ({"scenes": [...]}), e.g. '
        "configs/hypersim_train_tranche3.json",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download even when sentinel present"
    )
    args = parser.parse_args(argv)

    target = data_root() / "hypersim"
    target.mkdir(parents=True, exist_ok=True)

    if args.scenes and args.scenes_from:
        parser.error("--scenes and --scenes-from are exclusive")
    if args.scenes_from:
        args.scenes = json.loads(args.scenes_from.read_text(encoding="utf-8"))["scenes"]
    scenes = args.scenes or SCENES
    logger.info(f"target: {target}")
    logger.info(f"scenes ({len(scenes)}): first={scenes[0]} last={scenes[-1]}")

    session = requests.session()
    failed: list[tuple[str, str]] = []
    for i, scene in enumerate(scenes, 1):
        logger.info(f"[{i}/{len(scenes)}] {scene}")
        try:
            download_scene(scene, target, session, force=args.force)
        except Exception as e:
            logger.error(f"{scene} failed: {e}")
            failed.append((scene, str(e)))

    if failed:
        logger.error(f"{len(failed)} scenes failed:")
        for s, e in failed:
            logger.error(f"  {s}: {e}")
        return 1
    logger.success("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
