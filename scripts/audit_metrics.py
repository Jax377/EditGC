"""Metric invariant battery driver (Audit A).

Runs the correctness battery (:mod:`gconbench.eval.metric_audit`) over every
per-pair metric, **each in its own subprocess** so one native backbone crash
(segfault, OOM, missing toolchain) skips a single metric instead of killing the
run, the same reason ``gconbench-eval`` is ``--incremental``.

Usage::

    python scripts/audit_metrics.py                     # all metrics, auto device
    python scripts/audit_metrics.py --only met3r_consistency,depth_anything_v2_consistency
    python scripts/audit_metrics.py --exclude mllm_geometry_judge
    python scripts/audit_metrics.py --metric met3r_consistency   # single, in-process

Writes per-metric JSON sidecars + an aggregated ``summary.csv`` and
``SUMMARY.md`` under ``runs/metric_audit/``. Re-runs skip metrics whose sidecar
already exists (``--force`` to recompute). ``runs/metric_audit/`` holds the
recorded run of 2026-07-11: a later run goes to its own folder with
``--out-dir`` (for example ``runs/metric_audit_2026-11-16``), so the old record
stays next to the new one.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "runs" / "metric_audit"
JSON_PREFIX = "AUDIT_JSON:"

# mllm_geometry_judge (local Qwen3-VL-8B) is an oracle/not-default metric and
# heavy; excluded from the default sweep but runnable via --only.
DEFAULT_EXCLUDE = {"mllm_geometry_judge"}
# Give the heavy VLM more time if explicitly requested.
LONG_TIMEOUT = {"mllm_geometry_judge": 1800}


def _run_single(metric: str, device: str) -> dict:
    """In-process battery for one metric; prints one JSON line for the driver."""
    from gconbench.eval.metric_audit import audit_metric

    rec = audit_metric(metric, device).to_dict()
    print(JSON_PREFIX + json.dumps(rec))
    return rec


def _spawn(metric: str, device: str, timeout: int) -> dict:
    """Run one metric in a child process; parse its JSON line back out."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--metric", metric, "--device", device]
    try:
        proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return _stub(metric, device, "timeout", f"exceeded {timeout}s")
    # Find the JSON line (backbones spew logs; ours is prefixed and last).
    payload = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(JSON_PREFIX):
            payload = line[len(JSON_PREFIX) :]
            break
    if payload is not None:
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            pass
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
    return _stub(
        metric,
        device,
        "crash",
        f"exit {proc.returncode}, no JSON. tail: {' | '.join(tail)}",
    )


def _stub(metric: str, device: str, status: str, reason: str) -> dict:
    from gconbench.viewer.metric_info import info_for

    info = info_for(metric)
    return {
        "metric": metric,
        "group": info.group if info else "?",
        "lower_better": info.lower_better if info else True,
        "device": device,
        "status": status,
        "skipped": False,
        "skip_reason": None,
        "error": reason,
        "values": {},
        "derived": {},
        "checks": {},
    }


def resolve_out_dir(arg: str | None) -> Path:
    """The folder a run writes to: the default, or ``--out-dir`` (relative = from the repo)."""
    if arg is None:
        return OUT_DIR
    path = Path(arg)
    return path if path.is_absolute() else REPO / path


def _reaggregate(out_dir: Path = OUT_DIR) -> int:
    """Re-run the pure classifier over cached sidecars; rewrite statuses + summary."""
    from gconbench.eval.metric_audit import STOCHASTIC_METRICS, evaluate

    records: list[dict] = []
    for sc in sorted(out_dir.glob("*.json")):
        rec = json.loads(sc.read_text(encoding="utf-8"))
        vals = rec.get("values") or {}
        if vals:
            derived, checks, status, notes = evaluate(
                vals,
                group=rec.get("group", "geometry"),
                lower_better=rec.get("lower_better", True),
                stochastic=rec.get("metric") in STOCHASTIC_METRICS,
            )
            rec["derived"], rec["checks"] = derived, checks
            rec["status"], rec["notes"] = status, notes
            sc.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)
    _write_summary(records, out_dir)
    print(f"Reaggregated {len(records)} sidecars -> {out_dir / 'SUMMARY.md'}")
    return 0


def _fmt(x, nd: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "Y" if x else "N"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _write_summary(records: list[dict], out_dir: Path = OUT_DIR) -> None:
    rows = []
    for r in records:
        d = r.get("derived", {})
        c = r.get("checks", {})
        rows.append(
            {
                "metric": r["metric"],
                "group": r["group"],
                "status": r["status"],
                "device": r["device"],
                "break_badness": _fmt(d.get("break_badness")),
                "determinism_frac": _fmt(d.get("determinism_frac")),
                "reencode_frac": _fmt(d.get("reencode_frac")),
                "resize_frac": _fmt(d.get("resize_frac")),
                "leak_hue_frac": _fmt(d.get("leak_hue_frac")),
                "leak_brightness_frac": _fmt(d.get("leak_brightness_frac")),
                "max_leak_frac": _fmt(d.get("max_leak_frac")),
                "monotonicity": _fmt(d.get("monotonicity_spearman")),
                # Its own column: computed and compared against MONO_MIN, but not
                # part of the status (geometry metrics only, "-" otherwise).
                "monotonicity_pass": _fmt(c.get("monotonicity")),
                "discrimination": _fmt(c.get("discrimination")),
                "identity_is_floor": _fmt(c.get("identity_is_floor")),
                "determinism_ok": _fmt(c.get("determinism")),
                "flags": "; ".join(r.get("notes", [])),
                "note": (r.get("skip_reason") or r.get("error") or "").replace("\n", " ")[:160],
            }
        )
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    order = {
        "broken": 0,
        "degenerate": 1,
        "error": 2,
        "crash": 2,
        "timeout": 2,
        "skipped": 3,
        "ok": 4,
    }
    records_sorted = sorted(records, key=lambda r: (order.get(r["status"], 9), r["metric"]))
    counts: dict[str, int] = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    lines = ["# Metric invariant battery (Audit A: correctness)", ""]
    lines.append(
        "Every per-pair metric run through a synthetic invariant battery: identity "
        "floor, determinism (two runs), re-encode/resize sensitivity, "
        "gentle-recolour-vs-90deg-break discrimination, and warp-severity "
        "monotonicity. Fractions are of the metric's own 90deg-rotation response, "
        "so they compare across units (deg / nRMSE / px / cosine). `mono` is the "
        "Spearman correlation of the value with the severity of a perspective tilt "
        "(four rungs); `mono pass` says whether it reaches the threshold. It is "
        "reported, it is not part of the status."
    )
    lines.append("")
    lines.append(
        "**Status.** `ok` = passes every correctness invariant. `broken` = an "
        "invariant a correct metric must pass failed (non-finite, identity not the "
        "floor, no response, non-determinism, or a gentle recolour scoring less "
        "consistent than a 90deg break). `degenerate` = deterministic but returns a "
        "constant across the whole warp ladder, so it resolves no geometry on this "
        "fixture (typically a detector that found no objects). `skipped` = the "
        "metric honestly declined (missing GT/objects). `crash` = native process "
        "death. This battery is **correctness only**; appearance *contamination* is "
        "measured on real relight data (illum-rho, docs/metrics.md), not here. The "
        "aggressive-hue `leak` column is an OOD-fragility *screen* on abstract "
        "synthetic scenes, not a contamination verdict."
    )
    lines.append("")
    lines.append("Status counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    lines.append("")
    hdr = (
        "| metric | group | status | break Δ | determ. | reenc. | resize | "
        "leak hue | mono | mono pass | discrim | id-floor | flags |"
    )
    sep = "|" + "|".join(["---"] * 13) + "|"
    lines += [hdr, sep]
    for r in records_sorted:
        d = r.get("derived", {})
        c = r.get("checks", {})
        lines.append(
            f"| `{r['metric']}` | {r['group']} | **{r['status']}** | "
            f"{_fmt(d.get('break_badness'))} | {_fmt(d.get('determinism_frac'))} | "
            f"{_fmt(d.get('reencode_frac'))} | {_fmt(d.get('resize_frac'))} | "
            f"{_fmt(d.get('leak_hue_frac'))} | "
            f"{_fmt(d.get('monotonicity_spearman'))} | {_fmt(c.get('monotonicity'))} | "
            f"{_fmt(c.get('discrimination'))} | "
            f"{_fmt(c.get('identity_is_floor'))} | {'; '.join(r.get('notes', [])) or '-'} |"
        )
    # Call out the ones needing attention.
    flagged = [
        r
        for r in records_sorted
        if r["status"] in ("broken", "degenerate", "error", "crash", "timeout")
    ]
    if flagged:
        lines += ["", "## Needs attention", ""]
        for r in flagged:
            why = r.get("error") or r.get("skip_reason") or ""
            failed = [k for k, v in r.get("checks", {}).items() if v is False]
            detail = f"failed: {', '.join(failed)}" if failed else why.replace("\n", " ")[:200]
            lines.append(f"- `{r['metric']}` ({r['status']}): {detail}")
    lines.append("")
    (out_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


PROBES = ("identity", "reencode", "resize", "photo_hue", "photo_brightness", "break_rot90")
CHECKS = (
    "finite",
    "identity_is_floor",
    "responds_to_perturbation",
    "determinism",
    "discrimination",
    "monotonicity",
)


def _probe_values(rec: dict) -> dict[str, float | None]:
    """Every raw battery value of a record, flat: the six probes and the four tilt rungs."""
    v = rec.get("values") or {}
    out: dict[str, float | None] = {k: v.get(k) for k in PROBES}
    for d in v.get("ladder") or []:
        out[f"tilt_{d['severity']:.2f}"] = d.get("value")
    return out


def compare_runs(old_dir: Path, new_dir: Path) -> str:
    """Old next to new, per metric and check, as markdown (two battery run folders).

    Table 1: the status and each check, ``old -> new`` where they differ. Table 2: how
    far the raw values moved (largest relative change over the ten values, relative to
    the old 90 degree response so that a floor of 0 does not divide by zero) and the
    tilt monotonicity. A metric present on one side only is listed as such.
    """

    def load(d: Path) -> dict[str, dict]:
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))}

    old, new = load(old_dir), load(new_dir)

    def pair(a, b) -> str:
        fa, fb = _fmt(a), _fmt(b)
        return fa if fa == fb else f"{fa} -> {fb}"

    lines = [
        f"Old: `{old_dir.name}`. New: `{new_dir.name}`. A single entry means old and new agree.",
        "",
        "| metric | status | finite | id-floor | responds | determ. | discrim. | mono pass |",
        "|" + "|".join(["---"] * 8) + "|",
    ]
    for m in sorted(set(old) | set(new)):
        o, n = old.get(m), new.get(m)
        if o is None or n is None:
            only = "new run only" if o is None else "old run only (not registered today)"
            st = (n or o)["status"]
            lines.append(f"| `{m}` | {st} ({only}) | | | | | | |")
            continue
        co, cn = o.get("checks") or {}, n.get("checks") or {}
        cells = [pair(co.get(c), cn.get(c)) for c in CHECKS]
        status = o["status"] if o["status"] == n["status"] else f"{o['status']} -> {n['status']}"
        lines.append(f"| `{m}` | {status} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "| metric | values identical | largest move (share of the old 90 deg response) | at | "
        "90 deg response old -> new | mono old -> new |",
        "|" + "|".join(["---"] * 6) + "|",
    ]
    for m in sorted(set(old) & set(new)):
        o, n = old[m], new[m]
        vo, vn = _probe_values(o), _probe_values(n)
        keys = [k for k in vo if vo.get(k) is not None and vn.get(k) is not None]
        if not keys:
            lines.append(f"| `{m}` | no values on one side | | | | |")
            continue
        scale = abs((o.get("derived") or {}).get("break_badness") or 0.0) or 1.0
        moves = {k: abs(vn[k] - vo[k]) / scale for k in keys}
        worst = max(moves, key=moves.get)
        same = sum(1 for k in keys if vo[k] == vn[k])
        do, dn = o.get("derived") or {}, n.get("derived") or {}
        lines.append(
            f"| `{m}` | {same} of {len(keys)} | {moves[worst]:.2e} | {worst} | "
            f"{pair(do.get('break_badness'), dn.get('break_badness'))} | "
            f"{pair(do.get('monotonicity_spearman'), dn.get('monotonicity_spearman'))} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metric", help="Run one metric in-process and print its JSON.")
    ap.add_argument("--device", default=None, help="cuda|mps|cpu (default: auto).")
    ap.add_argument("--only", help="Comma list: only these metrics.")
    ap.add_argument("--exclude", help="Comma list: skip these metrics.")
    ap.add_argument("--timeout", type=int, default=900, help="Per-metric subprocess timeout (s).")
    ap.add_argument("--force", action="store_true", help="Recompute even if a sidecar exists.")
    ap.add_argument(
        "--reaggregate",
        action="store_true",
        help="Reclassify cached sidecars via evaluate() and rewrite the summary; "
        "no backbone re-run.",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Folder for the sidecars and the summary (default runs/metric_audit, "
        "the recorded run of 2026-07-11; give a new folder for a new run).",
    )
    ap.add_argument(
        "--compare-to",
        default=None,
        help="An older run folder: write COMPARE.md (old next to new) into --out-dir and stop.",
    )
    args = ap.parse_args(argv)
    out_dir = resolve_out_dir(args.out_dir)

    if args.compare_to:
        text = compare_runs(resolve_out_dir(args.compare_to), out_dir)
        (out_dir / "COMPARE.md").write_text(text, encoding="utf-8")
        print(text)
        return 0
    if args.reaggregate:
        return _reaggregate(out_dir)

    from gconbench.utils.device import resolve_device

    device = args.device or resolve_device()

    if args.metric:
        _run_single(args.metric, device)
        return 0

    from gconbench.eval.metric_audit import battery_metric_names

    names = battery_metric_names()
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        names = [n for n in names if n in want]
    else:
        excl = set(DEFAULT_EXCLUDE)
        if args.exclude:
            excl |= {s.strip() for s in args.exclude.split(",") if s.strip()}
        names = [n for n in names if n not in excl]

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for i, name in enumerate(names, 1):
        sidecar = out_dir / f"{name}.json"
        if sidecar.exists() and not args.force:
            records.append(json.loads(sidecar.read_text(encoding="utf-8")))
            print(f"[{i}/{len(names)}] {name}: cached ({records[-1]['status']})")
            continue
        timeout = LONG_TIMEOUT.get(name, args.timeout)
        print(f"[{i}/{len(names)}] {name}: running (timeout {timeout}s)...", flush=True)
        rec = _spawn(name, device, timeout)
        sidecar.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)
        print(f"    -> {rec['status']}")

    _write_summary(records, out_dir)
    print(f"\nWrote {out_dir / 'SUMMARY.md'} and summary.csv ({len(records)} metrics).")
    broken = [
        r["metric"]
        for r in records
        if r["status"] in ("broken", "degenerate", "error", "crash", "timeout")
    ]
    if broken:
        print("Needs attention: " + ", ".join(broken))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
