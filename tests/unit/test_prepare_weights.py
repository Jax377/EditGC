"""Reconstruct a small synthetic matcher without any upstream model files."""

import hashlib
import json
import runpy
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

from gconbench.scorer.maps import state_dict_sha256

SCRIPT = Path(__file__).resolve().parents[2] / "examples/prepare_weights.py"


def record(path):
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_reconstruct_and_verify(tmp_path, monkeypatch):
    prepare = runpy.run_path(str(SCRIPT))["prepare"]
    base = tmp_path / "base.pt"
    head = tmp_path / "editgc-head.pt"
    update = tmp_path / "update.npz"
    target = tmp_path / "editgc-matcher.pt"
    pins = tmp_path / "pins.json"
    initial = torch.tensor([1.0, -0.5], dtype=torch.float32)
    trained = torch.tensor([1.0e-9, 0.125], dtype=torch.float32)
    count = torch.tensor(42)
    torch.save({"f.encoder": initial, "matcher": initial, "counter": count}, base)
    head.write_bytes(b"synthetic head")
    np.savez(update, matcher=trained.double().numpy() - initial.numpy())

    expected = OrderedDict(matcher=trained, counter=count)
    metadata = {"model_kind": "ema", "steps": 9000}
    reference = tmp_path / "reference" / target.name
    reference.parent.mkdir()
    torch.save({"model": expected, **metadata}, reference)
    data = {
        "base_sha256": record(base)["sha256"],
        "update": {"name": update.name, "count": 1, **record(update)},
        "weights_sha256": state_dict_sha256(expected),
        "files": {target.name: record(reference), head.name: record(head)},
        "checkpoint": metadata,
    }
    pins.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setitem(prepare.__globals__, "PINS", pins)
    with pytest.raises(ValueError, match="official RoMa"):
        prepare(head, tmp_path)
    assert not target.exists()
    assert prepare(base, tmp_path) == target
    assert target.read_bytes() == reference.read_bytes()
    assert prepare(base, tmp_path) == target
    target.write_bytes(b"other model")
    with pytest.raises(ValueError, match="mismatch"):
        prepare(base, tmp_path)
    assert target.read_bytes() == b"other model"


@pytest.mark.parametrize(
    "change",
    [
        {"f.encoder": np.array([1.0])},
        {"unknown": np.array([1.0])},
        {"matcher": np.array([np.nan])},
        {"matcher": np.array([1.0, 1.0])},
        {"matcher": np.array([1.0], dtype=np.float32)},
    ],
)
def test_refuse_invalid_change(change):
    updated_model = runpy.run_path(str(SCRIPT))["updated_model"]
    with pytest.raises(ValueError):
        updated_model({"matcher": torch.zeros(1), "f.encoder": torch.zeros(1)}, change)
