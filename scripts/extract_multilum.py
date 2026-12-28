"""Extract Multi-Illumination zips into ``GCONBENCH_DATA_ROOT/multilum/{train,test}/``.

Each zip contains one folder per scene with 25 lighting-direction images plus
chrome/gray ball probes. Test JPG and test EXR share the same 30 scene names,
so extracting both into ``test/`` merges them naturally:

    multilum/test/{scene}/dir_N_mip2.jpg
    multilum/test/{scene}/dir_N_mip2.exr
    multilum/test/{scene}/probes/...

A ``.extracted_<zip>`` sentinel in each split dir makes reruns no-ops.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from gconbench.utils.paths import data_root

ZIP_TO_SPLIT = {
    "multi_illumination_train_mip2_jpg.zip": "train",
    "multi_illumination_train_mip2_exr.zip": "train",
    "multi_illumination_test_mip2_jpg.zip": "test",
    "multi_illumination_test_mip2_exr.zip": "test",
}


def extract_zip(zip_path: Path, target: Path, cleanup: bool) -> None:
    sentinel = target / f".extracted_{zip_path.name}"
    if sentinel.exists():
        logger.info(f"already extracted: {zip_path.name}")
        if cleanup and zip_path.exists():
            zip_path.unlink()
        return
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        for m in tqdm(members, desc=f"extract {zip_path.name}"):
            zf.extract(m, target)
    sentinel.write_text("ok\n")
    if cleanup:
        zip_path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="delete each .zip after successful extraction",
    )
    args = parser.parse_args(argv)

    root = data_root() / "multilum"
    if not root.exists():
        logger.error(f"{root} does not exist. Download the zips first.")
        return 1

    zips = sorted(p for p in root.glob("*.zip") if p.is_file())
    if not zips:
        logger.warning(f"no zips found in {root}")
        return 0

    logger.info(f"found {len(zips)} zip(s)")
    for zip_path in zips:
        split = ZIP_TO_SPLIT.get(zip_path.name)
        if split is None:
            logger.warning(f"unknown zip, skipping: {zip_path.name}")
            continue
        extract_zip(zip_path, root / split, cleanup=args.cleanup)

    logger.success("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
