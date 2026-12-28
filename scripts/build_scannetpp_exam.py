"""Build the ScanNet++ exam: the QC ladder over the pinned candidates, the pose QC
verdicts, exam_final, and the exam ladder of the final scenes, rebuilt alone and checked.

The candidates live in the eval-only configs/scannetpp_eval_qc.json (`exam`), because
configs/scannetpp_eval_scenes.json is hashed into every training checkpoint
(train_geowarp.run_code_files) and must not change while runs are live. The
scannetpp_pairs adapter reads a slice from a scene config, so each build writes a
generated, gitignored scene file into its own run dir ({SLICE: [scenes]} plus where it
came from) and passes it as scene_config. The adapter and its rules are unchanged: the
defaults that built runs/scannetpp_dev and runs/scannetpp_test (anchor_stride 24, at most
8 anchors, search window 24, targets 0/20/40/80/160/320 px, tolerance 0.35, max hole 0.35,
min valid 0.30).

  build-qc     ladder over every `exam` candidate          -> runs/scannetpp_exam_qc/
  (then)       python scripts/scannetpp_sift_epe.py --manifest runs/scannetpp_exam_qc/manifest.jsonl \\
                   --scenes <every candidate>
  write-qc     exam_qc (every candidate, pass/fail) and exam_final (the first N_FINAL
               passes in candidate order) into the QC file; refuses to write a short
               exam_final (fewer than N_FINAL passes: pin candidates 31+ first)
  build-final  ladder over exam_final alone                -> runs/scannetpp_exam/, and
               checks that its rows equal the QC build's rows of those scenes byte for
               byte and in order

Nothing is scored here. CPU (mesh ray casts at 1/4 resolution).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QC_JSON = REPO / "configs" / "scannetpp_eval_qc.json"
SLICE = "exam"
QC_RUN = "scannetpp_exam_qc"
FINAL_RUN = "scannetpp_exam"
N_FINAL = 20
SCREEN_JSON = "scannetpp_qc/scannetpp_exam_qc_scenes.json"  # under the runs root


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def select_final(cands: list[str], verdicts: dict, n: int = N_FINAL) -> tuple[list[str], bool]:
    """The first n candidates (in pinned order) whose verdict passes; a candidate with no
    verdict fails (unverifiable). Returns (final, short) with short True if fewer than n."""
    final = [s for s in cands if verdicts.get(s, {}).get("pass") is True][:n]
    return final, len(final) < n


def exam_qc(cands: list[str], verdicts: dict) -> dict:
    """Per candidate: the screen's numbers and pass/fail; no verdict = unverifiable."""
    out = {}
    for s in cands:
        v = verdicts.get(s)
        if v is None:
            out[s] = {"pairs": 0, "well_matched": 0, "median_epe_px": None,
                      "flags": ["unverifiable"], "pass": False}  # fmt: skip
            continue
        med = v["median_epe_px"]
        out[s] = {
            "pairs": v["pairs"],
            "well_matched": v["well_matched"],
            "median_epe_px": None if med != med else round(med, 4),  # NaN -> null
            "flags": list(v["flags"]),
            "pass": bool(v["pass"]),
        }
    return out


def write_scene_config(run_dir: Path, scenes: list[str], key: str, qc_sha: str) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    p = run_dir / "exam_scene_config.json"
    cfg = {
        "_from": {"file": "configs/scannetpp_eval_qc.json", "key": key, "qc_sha256": qc_sha},
        SLICE: list(scenes),
    }
    p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return p


def rows_of(lines: list[bytes], scenes: set[str]) -> list[bytes]:
    return [x for x in lines if json.loads(x)["provenance"]["scene"] in scenes]


def _build(run_id: str, scenes: list[str], key: str) -> Path:
    from gconbench.data.adapters.scannetpp_pairs import ScanNetPPPairsAdapter
    from gconbench.data.ingest import ingest
    from gconbench.utils.paths import data_root, runs_root

    cfg = write_scene_config(runs_root() / run_id, scenes, key, _sha_file(QC_JSON))
    adapter = ScanNetPPPairsAdapter(data_root() / "scannetpp", slice_name=SLICE, scene_config=cfg)
    out, n = ingest(adapter, run_id=run_id)
    print(f"{run_id}: {n} rows from {len(scenes)} scenes -> {out}", flush=True)
    return out


def summary(manifest: Path, hole_max: float = 0.05) -> dict:
    rows = [json.loads(x) for x in Path(manifest).read_text(encoding="utf-8").splitlines() if x]
    ident = [r for r in rows if float(r["provenance"]["flow_target"]) == 0]
    neg = [r for r in rows if float(r["provenance"]["flow_target"]) > 0]
    hf = [r for r in neg if not float(r["provenance"]["hole_frac_base"]) > hole_max]
    return {
        "rows": len(rows),
        "scenes": len({r["provenance"]["scene"] for r in rows}),
        "identity_anchors": len(ident),
        "negatives": len(neg),
        "hole_filtered_negatives": len(hf),
        "sha256": _sha_file(manifest),
    }


def main(argv: list[str] | None = None) -> int:
    from gconbench.utils.paths import runs_root

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("build-qc", "write-qc", "build-final"))
    a = ap.parse_args(argv)
    qc = json.loads(QC_JSON.read_text(encoding="utf-8"))
    cands = list(qc["exam"]["scenes"])

    if a.step == "build-qc":
        if "exam_final" in qc:
            raise SystemExit("exam_final is already recorded; the QC build is closed")
        out = _build(QC_RUN, cands, "exam")
        print(json.dumps(summary(out), indent=1))
        return 0

    if a.step == "write-qc":
        if "exam_final" in qc:
            raise SystemExit("exam_final is already recorded; refusing to rewrite it")
        screen_path = runs_root() / SCREEN_JSON
        screen = json.loads(screen_path.read_text(encoding="utf-8"))
        if (screen["gate_px"], screen["min_used"], screen["min_pairs"]) != (2.0, 50, 3):
            raise SystemExit(f"screen ran with other parameters: {screen}")
        if not set(cands) <= set(screen["scenes"]):
            raise SystemExit("screen did not report every candidate (run it with --scenes)")
        final, short = select_final(cands, screen["scenes"])
        if short:
            raise SystemExit(
                f"only {len(final)} of {len(cands)} candidates pass; pin candidates "
                f"{len(cands) + 1}+ in `exam` and screen them before writing exam_final"
            )
        qc["exam_qc"] = {
            "date": "2026-11-14",
            "screen_source": f"scripts/scannetpp_sift_epe.py on runs/{QC_RUN}/manifest.jsonl "
            f"(sha256 {_sha_file(runs_root() / QC_RUN / 'manifest.jsonl')}); output "
            f"runs/{SCREEN_JSON}",
            "rule_params": {"gate_px": 2.0, "min_used": 50, "min_pairs": 3},
            "screen": exam_qc(cands, screen["scenes"]),
        }
        qc["exam_final"] = {
            "date": "2026-11-14",
            "rule": f"The first {N_FINAL} candidates of `exam`, in pinned order, that pass the "
            "pose QC (exam_qc). Recorded before any scoring.",
            "scenes": final,
        }
        QC_JSON.write_bytes((json.dumps(qc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        n_pass = sum(v["pass"] for v in qc["exam_qc"]["screen"].values())
        print(f"exam_qc: {n_pass} of {len(cands)} pass; exam_final: {final}")
        return 0

    # build-final
    final = list(qc["exam_final"]["scenes"])
    out = _build(FINAL_RUN, final, "exam_final")
    qc_lines = (runs_root() / QC_RUN / "manifest.jsonl").read_bytes().splitlines(keepends=True)
    fin_lines = Path(out).read_bytes().splitlines(keepends=True)
    same = rows_of(qc_lines, set(final)) == fin_lines
    print(json.dumps({**summary(out), "equals_qc_build_rows": same}, indent=1))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
