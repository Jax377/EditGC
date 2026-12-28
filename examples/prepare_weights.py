"""Apply the EditGC training updates to a separately obtained RoMa v2.0.1 base."""

import argparse
import json
import os
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from gconbench.scorer.maps import state_dict_sha256
from gconbench.utils.hashing import sha256_file
from gconbench.utils.paths import external_root, weights_root

PINS = Path(__file__).resolve().parents[1] / "configs" / "editgc_weights.json"


def updated_model(base, changes):
    """Preserve the base key order and unchanged buffers. The encoder stays external."""
    model = OrderedDict((key, value) for key, value in base.items() if not key.startswith("f."))
    for name in changes:
        if name not in model:
            raise ValueError(f"Unknown or frozen parameter: {name}")
        original = model[name]
        delta = changes[name]
        if (
            original.dtype != torch.float32
            or delta.dtype != np.float64
            or delta.shape != tuple(original.shape)
            or not np.isfinite(delta).all()
        ):
            raise ValueError(f"Invalid parameter update: {name}")
        # Adding the differences in float64 restores the exact float32 EMA tensors.
        model[name] = (original.double() + torch.from_numpy(delta)).float()
    return model


def check_file(path, expected):
    if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
        raise ValueError(f"Checksum or size mismatch for {path}")


def prepare(base_path: Path, folder: Path) -> Path:
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    target = folder / "editgc-matcher.pt"
    check_file(folder / "editgc-head.pt", pins["files"]["editgc-head.pt"])
    if target.exists():
        check_file(target, pins["files"][target.name])
        return target

    patch = folder / pins["update"]["name"]
    check_file(patch, pins["update"])
    if sha256_file(base_path) != pins["base_sha256"]:
        raise ValueError(f"Expected the official RoMa v2.0.1 checkpoint at {base_path}")
    base = torch.load(base_path, map_location="cpu", weights_only=True, mmap=True)
    with np.load(patch, allow_pickle=False) as changes:
        if len(set(changes.files)) != pins["update"]["count"]:
            raise ValueError("Unexpected number of updated parameters")
        model = updated_model(base, changes)
    if state_dict_sha256(model) != pins["weights_sha256"]:
        raise ValueError("Reconstructed weights differ from the selected EditGC matcher")

    # Use a fixed basename because PyTorch includes it in the serialized archive.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        candidate = Path(temp) / target.name
        torch.save({"model": model, **pins["checkpoint"]}, candidate)
        check_file(candidate, pins["files"][target.name])
        candidate.replace(target)
    return target


def main():
    cache = Path(os.environ.get("TORCH_HOME") or external_root() / "cache")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=weights_root())
    parser.add_argument("--base", type=Path, default=cache / "hub/checkpoints/romav2.0.1.pt")
    args = parser.parse_args()
    try:
        path = prepare(args.base, args.weights)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"EditGC: {exc}\nSee docs/weights.md for the required files.\n")
    print(f"Verified the EditGC head and matcher at {path.parent}")


if __name__ == "__main__":
    main()
