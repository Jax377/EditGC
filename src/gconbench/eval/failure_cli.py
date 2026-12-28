"""Audit B driver: build the inspection queue, the panel, and the figures.

Wired as ``gconbench-calibrate failures``. Reads only the eval CSVs and manifests
of runs that already exist (no image compute, no GPU), and writes everything Audit
B needs into ``runs/<run-id>/_auditB/``:

  panel.csv       one row per metric: appearance sensitivity, geometry sensitivity,
                  floor, false-positive rate, the locus discriminator. The figure's
                  data, and the table the doc cites.
  queue.csv       the inspection queue: per metric, the worst geometry-preserved
                  controls by raw drift AND by appearance-residual.
  queue.json      the same queue in the shape the viewer's audit-queue panel loads.
  QUEUE.md        the human copy, with a deep link per row that opens the viewer on
                  that exact pair with the metric's diagnostic layer already on.
  audit_b_panel.{pdf,png}, audit_b_locus.{pdf,png}

and, with ``--cards``, a stub failure card per metric under ``docs/audits/audit_b/``
pre-filled with that metric's numbers and its three confirming pairs, leaving the
judgment fields (mechanism, confirming case, regression test) to be filled by hand
while walking the queue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gconbench.eval.failure_analysis import (
    DEFAULT_APPEARANCE_REF,
    Run,
    deep_link,
    false_positive_queue,
    load_run,
    read_validity_mask,
)
from gconbench.eval.failure_analysis import (
    panel as build_panel,
)
from gconbench.utils.paths import runs_root
from gconbench.viewer.metric_info import METRIC_INFO

CARD_TEMPLATE = """# Failure card: `{metric}`

*{label}*, {group}, {unit_note}. Audit B.
Audit A verdict: {audit_a}

## Measured

| | |
|---|---|
| appearance sensitivity (illum-ρ) | **{illum_rho}** {clean_tag} |
| geometry sensitivity (ρ-flow) | **{rho_flow}** vs the LPIPS null of {rho_flow_null} / **{beats_null}** |
| appearance-R² of the floor | **{appearance_r2}** |
| floor (median on identical geometry) | {floor_median} |
| median real edit | {edit_median} |
| false-positive rate vs a median edit | **{fp_rate}** |
| worst false positive | {worst_value} / above **{worst_edit_pct}** of real edits |

## Locus: {locus}

{locus_note}

## Mechanism

Describe which part of the estimator output accounts for this case.

## Confirming case

{confirming}

## Regression test

Record the smallest fixture that reproduces the failure and its expected result.
"""


def _fmt(v: object, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _audit_a_verdict(audit_a_dir: Path, metric: str) -> str:
    """The Audit A verdict of one card, read from the Audit A record.

    ``scripts/audit_metrics.py`` writes one ``<metric>.json`` per metric with a
    ``status``. The card prints that status or states that the verdict is missing.
    """
    record = audit_a_dir / f"{metric}.json"
    source = f"Audit A record `{audit_a_dir.name}`"
    if not record.is_file():
        return f"**no verdict on file** (no `{record.name}` in the {source})."
    status = json.loads(record.read_text(encoding="utf-8")).get("status")
    if not status:
        return f"**no verdict on file** (`{record.name}` in the {source} has no status)."
    if status == "ok":
        return f"**ok** (no correctness bug; any failure below is conceptual; {source})."
    return f"**{status}** ({source}; see `docs/metric_audit.md`)."


def _locus(r: pd.Series) -> tuple[str, str]:
    """Classify a metric's failure locus from its floor decomposition.

    The discriminator is how much of the false-positive floor an appearance model
    explains within scene. It is a measurement, not a label chosen by hand.
    """
    r2 = r.get("appearance_r2")
    if pd.isna(r2):
        return "unknown", "No appearance fit (insufficient controls)."
    if r2 >= 0.70:
        return (
            "comparator",
            "The floor **is** lighting: a within-scene appearance model explains "
            f"{r2:.0%} of this metric's variance on pairs whose geometry is identical. "
            "The estimator faithfully encoded an appearance change and the comparator "
            "counted it as geometry. Fixing this needs an appearance-invariant "
            "representation or comparator, not a steadier estimator.",
        )
    if r2 <= 0.35:
        fp = r.get("fp_rate_vs_edit_median")
        fp_s = "-" if pd.isna(fp) else f"{fp:.0%}"
        return (
            "estimator",
            "The floor is **not** lighting: an appearance model explains only "
            f"{r2:.0%} of the variance, yet the metric still reads at or above a median "
            f"real edit on {fp_s} of pairs whose geometry is identical. The failures are "
            "estimator instability (a flipped or dropped prediction) on pairs whose "
            "appearance change is unremarkable. Fixing this needs a steadier or "
            "better-conditioned estimator, not appearance invariance.",
        )
    return (
        "mixed",
        f"An appearance model explains {r2:.0%} of the floor: part leak, part "
        "estimator instability. Both queues (raw and residual) are worth walking; "
        "they will surface different pairs.",
    )


def _write_cards(
    panel: pd.DataFrame,
    queue: pd.DataFrame,
    cards_dir: Path,
    base_url: str,
    run_id: str,
    *,
    audit_a_dir: Path,
) -> list[Path]:
    cards_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for _, r in panel[panel["group"] == "geometry"].iterrows():
        m = r["metric"]
        info = METRIC_INFO[m]
        q = queue[queue["metric"] == m].sort_values("rank_raw").head(3)
        lines = []
        for _, c in q.iterrows():
            link = deep_link(
                base_url, run_id, c["pair_id"], (c["layers"] or "").split(";")[0] or None, "slider"
            )
            lines.append(
                f"- [`{c['scene'].split('/')[-1]}` dir_{c['ref_dir']}→dir_{c['var_dir']}]({link}) "
                f"- {info.label} = **{c['value']:.4g}** (above {c['edit_pct']:.0%} of real edits, "
                f"{c['fp_class']})"
            )
        worst = q.iloc[0] if len(q) else None
        locus, locus_note = _locus(r)
        gain = r.get("rho_flow_gain")
        if pd.isna(gain):
            beats = "not placeable on this axis"
        elif gain > 0:
            beats = f"beats it by {gain:+.2f}"
        else:
            beats = f"LOSES to it by {gain:+.2f}"
        card = CARD_TEMPLATE.format(
            metric=m,
            label=info.label,
            group=info.group,
            unit_note=f"unit `{info.unit}`" if info.unit else "unitless",
            audit_a=_audit_a_verdict(audit_a_dir, m),
            illum_rho=_fmt(r.get("illum_rho")),
            clean_tag="(lighting-robust)" if r.get("illum_rho", 1) < 0.6 else "(contaminated)",
            rho_flow=_fmt(r.get("rho_flow")),
            rho_flow_null=_fmt(r.get("rho_flow_null")),
            beats_null=beats,
            appearance_r2=_fmt(r.get("appearance_r2")),
            floor_median=_fmt(r.get("floor_median"), 4),
            edit_median=_fmt(r.get("edit_median"), 4),
            fp_rate=(
                "-"
                if pd.isna(r.get("fp_rate_vs_edit_median"))
                else f"{r['fp_rate_vs_edit_median']:.0%}"
            ),
            worst_value=_fmt(worst["value"], 4) if worst is not None else "-",
            worst_edit_pct=f"{worst['edit_pct']:.0%}" if worst is not None else "-",
            locus=locus,
            locus_note=locus_note,
            confirming="\n".join(lines) if lines else "No confirming case selected.",
        )
        p = cards_dir / f"{m}.md"
        p.write_text(card, encoding="utf-8")
        written.append(p)
    return written


def _write_queue_md(
    queue: pd.DataFrame, out: Path, run: Run, base_url: str, appearance_ref: str
) -> None:
    lines = [
        "# Audit B inspection queue",
        "",
        f"Run `{run.run_id}` · {len(queue)} items across {queue['metric'].nunique()} geometry "
        f"metrics · appearance reference `{appearance_ref}`.",
        "",
        "Every row is a pair whose **geometry is provably identical** (same scene, fixed",
        "camera, only the flash direction changed), so every non-floor value here is a",
        "false positive. Rows are queued two ways, and the two find different bugs:",
        "",
        "- `raw` / the metric's loudest false positives.",
        "- `residual` / the false positives left after regressing the metric on the",
        "  lighting swing *within scene*. What survives is movement that even a generous",
        "  appearance model cannot explain: estimator instability, not leak.",
        "- `both` / the metric's signature failure.",
        "",
        "`edit %` is the number that hurts: the fraction of **real editor edits** in the",
        "same 8 scenes that this metric scored as *more geometrically consistent* than this",
        "pure relight. Links open the viewer on the pair with the metric's own diagnostic",
        f"layer already on (launch with `gconbench-view --run-id {run.run_id} --port 8000`).",
        "",
    ]
    for m, g in queue.groupby("metric", sort=True):
        info = METRIC_INFO[m]
        lines += [
            f"## `{m}`",
            "",
            f"{info.label} · {info.unit or 'unitless'} · lower = more consistent",
            "",
            "| # | by | scene | pair | value | floor % | edit % | resid z | class | open |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, c in g.sort_values("rank_raw").iterrows():
            link = deep_link(
                base_url,
                run.run_id,
                c["pair_id"],
                (c["layers"] or "").split(";")[0] or None,
                "slider",
            )
            lines.append(
                f"| {c['rank_raw']} | {c['queued_by']} | {c['scene'].split('/')[-1]} | "
                f"dir_{c['ref_dir']}→dir_{c['var_dir']} | {c['value']:.4g} | "
                f"{c['floor_pct']:.0%} | **{c['edit_pct']:.0%}** | {_fmt(c['resid_z'], 2)} | "
                f"{c['fp_class']} | [view]({link}) |"
            )
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def cmd_failures(args: argparse.Namespace) -> int:
    from gconbench.viz import failure_panel

    run_dir = Path(args.run) if args.run else runs_root() / args.run_id
    excluded: set[str] = set()
    if args.exclude:
        excluded = read_validity_mask(args.exclude)
    run = load_run(run_dir, run_id=args.run_id, exclude=excluded)
    out_dir = Path(args.out) if args.out else run_dir / "_auditB"
    out_dir.mkdir(parents=True, exist_ok=True)

    p = build_panel(
        run,
        # '' skips an axis (see the option help); it must not reach the panel as a path.
        hypersim_dir=args.hypersim or None,
        synthwarp_dir=args.synthwarp or None,
        appearance_ref=args.appearance_ref,
        hypersim_evals=tuple(g for g in args.hypersim_evals.split(",") if g),
    )
    q = false_positive_queue(run, top_n=args.top_n, appearance_ref=args.appearance_ref)

    p.to_csv(out_dir / "panel.csv", index=False)
    q.to_csv(out_dir / "queue.csv", index=False)
    (out_dir / "queue.json").write_text(
        json.dumps(
            {
                "run_id": run.run_id,
                "appearance_ref": args.appearance_ref,
                "items": [
                    {
                        k: (None if pd.isna(v) else v)
                        for k, v in row.items()
                        if k
                        in {
                            "metric",
                            "pair_id",
                            "scene",
                            "queued_by",
                            "rank_raw",
                            "rank_resid",
                            "value",
                            "floor_pct",
                            "edit_pct",
                            "resid_z",
                            "fp_class",
                            "layers",
                            "ref_dir",
                            "var_dir",
                        }
                    }
                    for row in q.to_dict("records")
                ],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    _write_queue_md(q, out_dir / "QUEUE.md", run, args.viewer_url, args.appearance_ref)

    figs: list[Path] = []
    if args.hypersim:
        figs += failure_panel.render(p, args.fig_dir or out_dir)
        figs += failure_panel.render_locus(p, args.fig_dir or out_dir)
        if "mdgc_px" in p.columns and p["mdgc_px"].notna().any():
            figs += failure_panel.render_mdgc(p, args.fig_dir or out_dir)

    cards: list[Path] = []
    if args.cards and not args.audit_a:
        # Require an explicit record so that the cards refer to the evaluated code.
        raise SystemExit(
            "--cards needs --audit-a <Audit A record folder>, e.g. runs/metric_audit_<date>"
        )
    if args.cards:
        cards = _write_cards(
            p,
            q,
            Path(args.cards_dir),
            args.viewer_url,
            run.run_id,
            audit_a_dir=Path(args.audit_a),
        )

    geom = p[p["group"] == "geometry"]
    print(
        f"Audit B · run {run.run_id} · {len(run.controls)} control cells, {len(run.edits)} edit cells"
    )
    # Say it out loud. A masked run whose output does not announce the mask is
    # indistinguishable from an unmasked one, and the two give different numbers.
    if excluded:
        print(f"  EXCLUDED {len(excluded)} invalid generations  ({args.exclude})")
    print(f"  panel  -> {out_dir / 'panel.csv'}  ({len(p)} metrics)")
    print(f"  queue  -> {out_dir / 'queue.csv'}  ({len(q)} items, {q['metric'].nunique()} metrics)")
    print(f"  md     -> {out_dir / 'QUEUE.md'}")
    for f in figs:
        print(f"  fig    -> {f}")
    if cards:
        print(f"  cards  -> {Path(args.cards_dir)}  ({len(cards)} metrics)")
    print()
    # ASCII header on purpose: a Windows cp1252 console mangles the Greek and the
    # superscript this table uses everywhere else (markdown, figures).
    print(
        f"{'metric':32} {'illum-rho':>10} {'rho-flow':>9} {'gain':>6} "
        f"{'app-R2':>7} {'FP-rate':>8} {'locus':>11}"
    )
    for _, r in geom.sort_values("illum_rho").iterrows():
        locus, _ = _locus(r)
        print(
            f"{r['metric']:32} {_fmt(r['illum_rho']):>10} {_fmt(r.get('rho_flow')):>9} "
            f"{_fmt(r.get('rho_flow_gain'), 2):>6} {_fmt(r['appearance_r2']):>7} "
            f"{_fmt(r['fp_rate_vs_edit_median']):>8} {locus:>11}"
        )
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    f = sub.add_parser(
        "failures", help="Audit B: false-positive queue + sensitivity panel + figures"
    )
    f.add_argument("--run-id", default="multilum_test")
    f.add_argument("--run", default=None, help="run dir (default runs/<run-id>)")
    f.add_argument("--out", default=None, help="default runs/<run-id>/_auditB")
    f.add_argument(
        "--hypersim",
        default=str(runs_root() / "hypersim_calib"),
        help="run dir supplying the measured-flow geometry axis ('' to skip, and skip the figures)",
    )
    f.add_argument(
        "--hypersim-evals",
        default="eval*.csv",
        help="comma list of eval-file globs under the --hypersim dir; a later file wins a "
        "duplicated cell. For runs/hypersim_ladder_v2 on the revised population pass "
        "_eval/eval_retest.csv ALONE (the re-score on the fixed population). Do not add "
        "eval*.csv: the July files hold eight metrics that are no longer registered and "
        "would fill every cell the re-score lacks",
    )
    f.add_argument(
        "--synthwarp",
        default=str(runs_root() / "calibration_synthwarp"),
        help="run dir supplying the synthetic-warp robustness axis ('' to skip)",
    )
    f.add_argument("--appearance-ref", default=DEFAULT_APPEARANCE_REF)
    f.add_argument("--top-n", type=int, default=8, help="queue depth per metric per ranking")
    # Invalid generations inflate the reference distribution used to compute
    # false positive percentiles. Exclude them using the reviewed mask.
    f.add_argument(
        "--exclude",
        default=None,
        help="configs/qc/<run>_invalid.json: drop hand-reviewed invalid generations",
    )
    f.add_argument("--viewer-url", default="http://127.0.0.1:8000")
    f.add_argument("--fig-dir", default="docs/figures", help="default docs/figures")
    f.add_argument("--cards", action="store_true", help="write stub failure cards")
    f.add_argument("--cards-dir", default="docs/audits/audit_b")
    f.add_argument(
        "--audit-a",
        default=None,
        help="folder of the Audit A record (scripts/audit_metrics.py --out-dir), one "
        "<metric>.json each: a card takes its Audit A verdict from it. Required with "
        "--cards; there is no default record",
    )
    f.set_defaults(func=cmd_failures)
