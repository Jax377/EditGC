"""The queue guard: a head is only trained or evaluated on whole caches (tiny fixtures)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gconbench.scorer.cache import write_entry
from gconbench.scorer.cache_guard import check_cache, main
from gconbench.scorer.homography import FIT_VERSION

G = 8
TAG = "romav2_201_raw640"


def _cache(path, scenes, fit_version=FIT_VERSION, matcher=TAG, dataset="hypersim"):
    z = np.zeros((G, G), np.float32)
    maps = {"disp_ab": np.zeros((G, G, 2), np.float32), "cert_ab": z, "disp_ba": np.zeros((G, G, 2), np.float32), "cert_ba": z}  # fmt: skip
    for i, sc in enumerate(scenes):
        rec = {"recipe": "identity", "scene": sc, "dataset": dataset, "matcher": matcher}
        if fit_version is not None:
            rec["fit_version"] = fit_version
        write_entry(path, f"identity-{i:03d}", maps, z.astype(np.uint8), z.astype(np.uint8), rec)
    return path


@pytest.fixture
def exclusions(tmp_path):
    p = tmp_path / "exclusions.json"
    entries = [
        {
            "scene": "test_scene",
            "reason": "Test slice toy of the shared split.",
            "date": "2026-10-14",
        },
        {"scene": "bad_label", "reason": "Camera convention check failed.", "date": "2026-10-17"},
    ]
    p.write_text(json.dumps({"hypersim": entries}), encoding="utf-8")
    return p


def test_a_whole_cache_passes(tmp_path, exclusions):
    c = _cache(tmp_path / "c", ["a", "a", "b"])
    fails, summary = check_cache(c, 3, TAG, dev=False, exclusions=exclusions)
    assert fails == [] and summary["pairs"] == 3 and summary["scenes"] == 2


def test_a_partial_cache_fails(tmp_path, exclusions):
    c = _cache(tmp_path / "c", ["a", "a", "b"])
    assert "expected 4" in check_cache(c, 4, TAG, dev=False, exclusions=exclusions)[0][0]
    (c / "identity-001.npz").unlink()
    fails, _ = check_cache(c, 3, TAG, dev=False, exclusions=exclusions)
    assert len(fails) == 1 and "without a file" in fails[0]
    assert check_cache(tmp_path / "absent", 3, TAG, dev=False, exclusions=exclusions)[0]


def test_another_fit_version_or_matcher_fails(tmp_path, exclusions):
    old = _cache(tmp_path / "old", ["a"], fit_version=None)  # a record without the field: 1
    assert "fit versions [1]" in check_cache(old, 1, TAG, dev=False, exclusions=exclusions)[0][0]
    other = _cache(tmp_path / "other", ["a"], matcher="romav1_raw")
    assert "matcher tags" in check_cache(other, 1, TAG, dev=False, exclusions=exclusions)[0][0]


def test_excluded_scenes_fail_by_role(tmp_path, exclusions):
    test = _cache(tmp_path / "t", ["a", "test_scene"])
    bad = _cache(tmp_path / "b", ["a", "bad_label"])
    # a test-slice scene is refused in every cache
    assert "test-slice" in check_cache(test, 2, TAG, dev=True, exclusions=exclusions)[0][0]
    assert "excluded" in check_cache(test, 2, TAG, dev=False, exclusions=exclusions)[0][0]
    # a scene excluded for its matcher labels is refused in training caches only
    assert check_cache(bad, 2, TAG, dev=True, exclusions=exclusions)[0] == []
    assert "excluded" in check_cache(bad, 2, TAG, dev=False, exclusions=exclusions)[0][0]


def test_cli_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    _cache(tmp_path / "c", ["scene_not_on_any_list", "scene_not_on_any_list"])
    assert main(["--matcher", TAG, "--train", "c=2"]) == 0
    assert "all caches whole" in capsys.readouterr().out
    assert main(["--matcher", TAG, "--train", "c=3"]) == 1
    assert "FAIL" in capsys.readouterr().out
