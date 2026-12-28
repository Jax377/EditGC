"""Tests for the gconbench-eval CLI driver."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pyiqa", reason="pyiqa not installed")

from gconbench.data.manifest import write_manifest
from gconbench.eval import cli
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_file


def _pair(idx, data_root):
    refs = []
    rng = np.random.default_rng(idx)
    for kind in ("in", "out"):
        arr = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        p = data_root / f"{idx}_{kind}.png"
        Image.fromarray(arr).save(p)
        refs.append(
            ImageRef(
                path=p.relative_to(data_root).as_posix(),
                sha256=sha256_file(p),
                height=48,
                width=48,
                channels=3,
                colorspace="sRGB",
            )
        )
    return CanonicalPair(
        pair_id=f"c{idx}",
        source_id="synthetic",
        source_version="v1",
        pair_kind="model_edit",
        input=refs[0],
        output=refs[1],
        geometry=Geometry(),
        license="CC0",
        provenance={"adapter_version": "0.1.0"},
    )


def test_cli_list_returns_zero(capsys) -> None:
    assert cli.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "pyiqa_ssim" in out and "clean_fid" in out


def test_cli_runs_and_writes_csv(tmp_path, monkeypatch) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))
    manifest = data_root / "m.jsonl"
    write_manifest(manifest, [_pair(i, data_root) for i in range(2)])
    out_csv = tmp_path / "results.csv"

    rc = cli.main(
        [
            "--manifest",
            str(manifest),
            "--metrics",
            "pyiqa_ssim,clean_fid,neurvps_vp_consistency",
            "--device",
            "cpu",
            "--out",
            str(out_csv),
        ]
    )
    assert rc == 0
    assert out_csv.exists()
    import csv

    with out_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    metrics = {r["metric"] for r in rows}
    assert {"pyiqa_ssim", "clean_fid", "neurvps_vp_consistency"} <= metrics
    # The buffered writer carries the same column contract as the incremental one
    # (schema test: tests/unit/test_eval_csv_coverage.py). Set-level and non-
    # correspondence metrics have no coverage: pandas writes NaN as empty.
    assert "certainty_coverage" in fieldnames
    assert all(r["certainty_coverage"] in ("", "nan") for r in rows)


def test_cli_missing_manifest_errors() -> None:
    with pytest.raises(SystemExit):
        cli.main(["--manifest", "does_not_exist.jsonl", "--metrics", "pyiqa_ssim"])


def test_cli_set_level_failure_does_not_abort_run(tmp_path, monkeypatch) -> None:
    """A crashing set-level metric (e.g. clean_fid hitting a missing image)
    must yield a skipped row, not discard the whole run before the CSV write
    (audit M10)."""
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))
    manifest = data_root / "m.jsonl"
    write_manifest(manifest, [_pair(0, data_root)])
    out_csv = tmp_path / "results.csv"

    from gconbench.metrics.fid import CleanFidSet

    def _boom(self, pairs):
        raise FileNotFoundError("image vanished")

    monkeypatch.setattr(CleanFidSet, "compute_over_pairs", _boom)

    rc = cli.main(
        [
            "--manifest",
            str(manifest),
            "--metrics",
            "pyiqa_ssim,clean_fid",
            "--device",
            "cpu",
            "--out",
            str(out_csv),
        ]
    )
    assert rc == 0
    assert out_csv.exists()
    import csv

    rows = list(csv.DictReader(out_csv.open()))
    fid_rows = [r for r in rows if r["metric"] == "clean_fid"]
    assert len(fid_rows) == 1
    assert fid_rows[0]["skipped"] == "True"
    assert "FileNotFoundError" in fid_rows[0]["reason"]
    # The per-pair metric still wrote its rows.
    assert any(r["metric"] == "pyiqa_ssim" for r in rows)
    # Atomic write left no tmp file behind.
    assert not out_csv.with_suffix(out_csv.suffix + ".tmp").exists()
