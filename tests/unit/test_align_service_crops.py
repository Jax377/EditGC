"""scripts/align_service_crops.py: the acceptance gate on the preserving cells."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import align_service_crops as asc


def _fit(sx: float, sy: float = 1.0, dx: float = 0.05, dy: float = 0.05) -> dict:
    return {"sx": sx, "sy": sy, "dx": dx, "dy": dy}


def test_whole_pixel_residual_passes_and_the_uncropped_bucket_fails():
    assert asc.gate_verdict([_fit(0.99968), _fit(0.99970), _fit(0.99965)])["verdict"] == "PASS"
    assert asc.gate_verdict([_fit(1.0064), _fit(1.0063), _fit(1.0066)])["verdict"] == "FAIL"


def test_gate_reads_medians_and_shift():
    fits = [_fit(1.0), _fit(1.0), _fit(1.01)]  # one outlier does not move the median
    assert asc.gate_verdict(fits)["verdict"] == "PASS"
    assert asc.gate_verdict([_fit(1.0, dx=0.5)] * 3)["verdict"] == "FAIL"
    assert asc.gate_verdict([{"sx": None}])["verdict"] == "FAIL"


def _service_run(tmp_path, monkeypatch, n: int = 3):
    """A run of ``n`` preserving nb-pro cells cut by the service as on Hypersim:
    1024x768 in, rows 1.707 to 766.293 returned at 1200x896."""
    import cv2
    import numpy as np
    from PIL import Image

    from gconbench.data.alignment import cover_crop_box
    from gconbench.data.manifest import write_manifest
    from gconbench.schema import CanonicalPair, ImageRef

    data, runs = tmp_path / "data", tmp_path / "runs"
    (data / "img").mkdir(parents=True)
    (runs / "r").mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data))
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(runs))
    box = cover_crop_box(1024, 768, 1200, 896)
    pairs = []
    for i in range(n):
        noise = np.random.default_rng(i).integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
        a = Image.fromarray(cv2.resize(noise, (1024, 768), interpolation=cv2.INTER_CUBIC))
        a.save(data / "img" / f"a{i}.png")
        a.resize((1200, 896), Image.Resampling.LANCZOS, box=box).save(data / "img" / f"b{i}.png")

        def ref(name: str, w: int, h: int) -> ImageRef:
            return ImageRef(
                path=f"img/{name}",
                sha256="a" * 64,
                height=h,
                width=w,
                channels=3,
                colorspace="sRGB",
            )

        pairs.append(
            CanonicalPair(
                pair_id=f"p{i}",
                source_id="s",
                source_version="v1",
                pair_kind="model_edit",
                input=ref(f"a{i}.png", 1024, 768),
                output=ref(f"b{i}.png", 1200, 896),
                license="CC0",
                provenance={
                    "provider_id": "vertex_gemini_nano_banana_pro",
                    "provider_version": "sdk/model-a",
                    "preset_category": "preserving",
                    "preset_name": "pre_noop",
                },
            )
        )
    # a row of another editor at the same sizes: never aligned, must stay byte-identical
    other = dict(pairs[0].provenance, provider_id="flux2_klein_4b")
    pairs.append(pairs[0].model_copy(update={"pair_id": "other", "provenance": other}))
    manifest = runs / "r" / "manifest.jsonl"
    write_manifest(manifest, pairs)
    return manifest


def test_exact_mode_writes_the_whole_pixel_crop_and_the_matching_output_box(tmp_path, monkeypatch):
    import json

    from gconbench.data.manifest import read_manifest

    manifest = _service_run(tmp_path, monkeypatch)
    before = manifest.read_bytes()

    monkeypatch.setattr(sys, "argv", ["align_service_crops.py", "--run", "r", "--exact"])
    assert asc.main() == 0  # dry run: gate passes, nothing written
    assert manifest.read_bytes() == before

    monkeypatch.setattr(sys, "argv", ["align_service_crops.py", "--run", "r", "--exact", "--apply"])
    assert asc.main() == 0
    rows = list(read_manifest(manifest))
    assert [r.pair_id for r in rows] == ["p0", "p1", "p2", "other"]  # same rows, same order
    assert [r.input.crop for r in rows[:3]] == [(0, 2, 1024, 766)] * 3
    assert [r.output.resample_box for r in rows[:3]] == [(0.0, 0.34375, 1200.0, 895.65625)] * 3
    # nothing else changed: without the two fields and the alignment note, the old rows
    old_lines, new_lines = before.splitlines(), manifest.read_bytes().splitlines()
    assert new_lines[3] == old_lines[3]
    for old, new in zip(old_lines[:3], new_lines[:3], strict=True):
        row = json.loads(new)
        del row["input"]["crop"], row["output"]["resample_box"]
        del row["provenance"]["alignment_json"]
        assert row == json.loads(old)
    rec = json.loads(rows[0].provenance["alignment_json"])
    assert rec["rule"] == "service_cover_crop_exact"
    assert rec["crop"] == [0, 2, 1024, 766]
    assert rec["output_box"] == [0.0, 0.34375, 1200.0, 895.65625]
    assert (manifest.parent / "_align" / "manifest.pre_align.jsonl").read_bytes() == before
    assert json.loads((manifest.parent / "align_flags.json").read_text()) == ["p0", "p1", "p2"]

    # a second pass finds every row aligned and changes nothing
    after = manifest.read_bytes()
    assert asc.main() == 0
    assert manifest.read_bytes() == after


def test_the_whole_pixel_mode_still_writes_no_output_box(tmp_path, monkeypatch):
    """The multilum method (2026-10-20) is unchanged. On this 1.7 px vertical cut its
    rounding leaves a scale of 0.99923, outside the gate, so nothing is written."""
    manifest = _service_run(tmp_path, monkeypatch)
    before = manifest.read_bytes()
    monkeypatch.setattr(sys, "argv", ["align_service_crops.py", "--run", "r", "--apply"])
    assert asc.main() == 1
    assert manifest.read_bytes() == before


def _whole_pixel_aligned(manifest):
    """Give every nb-pro row the whole-pixel crop and note of the 2026-10-20 method, as the
    87 multilum cells carry it (here the exact crop of A happens to be the rounded one)."""
    import json

    from gconbench.data.alignment import cover_crop_box, crop_pixels
    from gconbench.data.manifest import read_manifest, write_manifest

    box = cover_crop_box(1024, 768, 1200, 896)
    rows = []
    for r in read_manifest(manifest):
        if r.provenance["provider_id"] == "vertex_gemini_nano_banana_pro":
            prov = dict(r.provenance, alignment_json=json.dumps({"rule": "service_cover_crop"}))
            r = r.model_copy(
                update={
                    "input": r.input.model_copy(update={"crop": crop_pixels(box)}),
                    "provenance": prov,
                }
            )
        rows.append(type(r).model_validate(r.model_dump()))
    write_manifest(manifest, rows)


def test_exact_mode_upgrades_rows_that_carry_the_whole_pixel_crop(tmp_path, monkeypatch):
    """The 87 multilum cells (2026-11-20): rows aligned by the whole-pixel method get the
    output box on an --exact apply; their crop stays, the old note is kept inside the new."""
    import json

    from gconbench.data.manifest import read_manifest

    manifest = _service_run(tmp_path, monkeypatch)
    _whole_pixel_aligned(manifest)
    before = manifest.read_bytes()

    monkeypatch.setattr(sys, "argv", ["align_service_crops.py", "--run", "r", "--apply"])
    assert asc.main() == 0  # whole-pixel mode: already aligned, nothing to do
    assert manifest.read_bytes() == before

    monkeypatch.setattr(sys, "argv", ["align_service_crops.py", "--run", "r", "--exact", "--apply"])
    assert asc.main() == 0
    rows = list(read_manifest(manifest))
    assert [r.pair_id for r in rows] == ["p0", "p1", "p2", "other"]
    assert [r.input.crop for r in rows[:3]] == [(0, 2, 1024, 766)] * 3
    assert [r.output.resample_box for r in rows[:3]] == [(0.0, 0.34375, 1200.0, 895.65625)] * 3
    assert rows[3].input.crop is None and rows[3].output.resample_box is None
    rec = json.loads(rows[0].provenance["alignment_json"])
    assert rec["rule"] == "service_cover_crop_exact"
    assert rec["upgraded_from"] == {"rule": "service_cover_crop"}
    assert (manifest.parent / "_align" / "manifest.pre_align.jsonl").read_bytes() == before

    after = manifest.read_bytes()
    assert asc.main() == 0  # a second pass finds every row exactly aligned
    assert manifest.read_bytes() == after


def test_exact_mode_refuses_a_whole_pixel_crop_it_would_not_write(tmp_path, monkeypatch):
    """An existing crop that differs from the exact crop of A is not upgraded: nothing written."""
    from gconbench.data.manifest import read_manifest, write_manifest

    manifest = _service_run(tmp_path, monkeypatch)
    rows = list(read_manifest(manifest))
    rows[0] = type(rows[0]).model_validate(
        rows[0]
        .model_copy(update={"input": rows[0].input.model_copy(update={"crop": (0, 1, 1024, 767)})})
        .model_dump()
    )
    write_manifest(manifest, rows)
    before = manifest.read_bytes()
    monkeypatch.setattr(sys, "argv", ["align_service_crops.py", "--run", "r", "--exact", "--apply"])
    assert asc.main() == 1
    assert manifest.read_bytes() == before


def _append_row(manifest, pair_id: str, version: str, category: str = "changing"):
    """One more nb-pro row at the bucket size, made from the first row of the run."""
    from gconbench.data.manifest import read_manifest, write_manifest

    rows = list(read_manifest(manifest))
    first = next(r for r in rows if r.pair_id == "p0")
    prov = dict(first.provenance, provider_version=version, preset_category=category)
    prov.pop("alignment_json", None)
    new = first.model_copy(
        update={
            "pair_id": pair_id,
            "provenance": prov,
            "input": first.input.model_copy(update={"crop": None}),
            "output": first.output.model_copy(update={"resample_box": None}),
        }
    )
    write_manifest(manifest, [*rows, type(new).model_validate(new.model_dump())])


def test_a_second_apply_keeps_the_first_backup_and_merges_the_id_list(tmp_path, monkeypatch):
    """A new alignable row after a first apply (a regenerated cell): the true pre-align copy
    stays, the second apply gets its own backup, and align_flags.json keeps the earlier ids."""
    import json

    from gconbench.data.manifest import read_manifest

    manifest = _service_run(tmp_path, monkeypatch)
    original = manifest.read_bytes()
    monkeypatch.setattr(sys, "argv", ["align_service_crops.py", "--run", "r", "--exact", "--apply"])
    assert asc.main() == 0
    _append_row(manifest, "new", "sdk/model-a", "preserving")  # the gate fits preserving cells
    before_second = manifest.read_bytes()
    assert asc.main() == 0

    rows = {r.pair_id: r for r in read_manifest(manifest)}
    assert rows["new"].input.crop == (0, 2, 1024, 766)
    assert rows["new"].output.resample_box == (0.0, 0.34375, 1200.0, 895.65625)
    align = manifest.parent / "_align"
    assert (align / "manifest.pre_align.jsonl").read_bytes() == original
    stamped = sorted(align.glob("manifest.pre_*.jsonl"))
    assert len(stamped) == 3  # the original copy plus one stamped copy per apply
    assert before_second in [p.read_bytes() for p in stamped]
    assert len(list(align.glob("gate*.csv"))) == 3
    flags = json.loads((manifest.parent / "align_flags.json").read_text())
    assert flags == ["new", "p0", "p1", "p2"]
