"""Plot the per-metric relationship between appearance and geometry sensitivity.

The horizontal axis measures the within-scene absolute Spearman correlation
with LPIPS under changes of lighting. The vertical axis measures the
Spearman correlation with ground-truth reprojection flow on Hypersim.
The horizontal reference line shows LPIPS on the same flow axis.

The smaller panels use synthetic warps and editor outputs. Marker shape
and colour identify the metric group. Each point carries its short code.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from gconbench.viewer.metric_info import METRIC_INFO

# Validated categorical slots (scripts/validate_palette.js, light surface):
# worst adjacent CVD dE 73.6, well clear of the >=12 target. The aqua contrast
# WARN (2.74:1) is relieved by the direct labels every point carries.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e5e4e0"
GEOM = "#2a78d6"  # Metrics under audit
APPEAR = "#1baf7a"  # Appearance baselines
TARGET_FILL = "#eef1f4"

# The "lighting-robust core" boundary of docs/metrics.md. Below this a metric is
# called clean; it is a reporting convention, drawn as a threshold, not a grid line.
CLEAN_X = 0.60


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=0.8)


def _scatter(ax: plt.Axes, df: pd.DataFrame, ycol: str, *, label_all: bool = True) -> None:
    """Plot one point per metric: colour + shape by group, direct-labelled."""
    for group, colour, marker, filled in (
        ("geometry", GEOM, "o", True),
        ("appearance", APPEAR, "^", False),
    ):
        d = df[(df["group"] == group)].dropna(subset=[ycol, "illum_rho"])
        if d.empty:
            continue
        ax.scatter(
            d["illum_rho"],
            d[ycol],
            s=46,
            marker=marker,
            facecolors=colour if filled else "none",
            edgecolors=colour,
            # 2px surface ring on overlapping marks (mark spec), not a border
            # drawn to separate them.
            linewidths=1.6 if filled else 1.4,
            zorder=3,
            clip_on=False,
        )
        if filled:
            ax.scatter(
                d["illum_rho"],
                d[ycol],
                s=46,
                marker=marker,
                facecolors="none",
                edgecolors=SURFACE,
                linewidths=1.6,
                zorder=2,
            )
        if label_all:
            for _, r in d.iterrows():
                ax.annotate(
                    METRIC_INFO[r["metric"]].short,
                    (r["illum_rho"], r[ycol]),
                    textcoords="offset points",
                    xytext=_LABEL_CANDIDATES[0][:2],
                    fontsize=7.2,
                    color=INK_2,
                    zorder=4,
                    gid=LABEL_GID,
                )


# Direct labels are placed by `_place_labels` once the layout is final. Each candidate is
# (dx, dy) in points from the marker plus the horizontal anchor, tried in this order;
# the first that collides with nothing wins. (Until 2026-11-16 a heuristic flipped a
# "crowded" label below-left, and three neighbours flipped onto the same spot.)
LABEL_GID = "metric-label"
_LABEL_CANDIDATES: tuple[tuple[float, float, str], ...] = (
    (7, 4, "left"),
    (7, -10, "left"),
    (0, 8, "center"),
    (0, -15, "center"),
    (-7, 4, "right"),
    (-7, -10, "right"),
    (13, -3, "left"),
    (-13, -3, "right"),
    (10, 14, "left"),
    (-10, 14, "right"),
    (10, -21, "left"),
    (-10, -21, "right"),
)
_MARKER_HALF_PT = 4.5  # half the marker box (s=46 -> ~6.8 pt across) plus its ring


def _overlap(a, b) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def _place_labels(fig: plt.Figure) -> None:
    """Place every metric label so it overlaps no other label, marker or fixed text.

    Runs on the finished layout (limits, titles, legend set), reads the rendered text
    boxes, and walks the labels top to bottom: each takes the first candidate offset
    whose box overlaps nothing already placed, no marker, no other text or legend of the
    axes, stays inside the axes, and whose centre lies nearer its own marker than any
    other (so a reader pairs label and point correctly); if every candidate fails, the
    least-bad one. Deterministic, so a re-render is byte-stable.
    """
    from matplotlib.transforms import Bbox

    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    for ax in fig.axes:
        labels = [t for t in ax.texts if t.get_gid() == LABEL_GID]
        if not labels:
            continue
        frame = ax.get_window_extent(renderer)
        half = _MARKER_HALF_PT * px_per_pt
        markers = []
        for t in labels:
            x, y = ax.transData.transform(t.xy)
            markers.append(Bbox.from_extents(x - half, y - half, x + half, y + half))
        fixed = [t.get_window_extent(renderer) for t in ax.texts if t.get_gid() != LABEL_GID]
        legend = ax.get_legend()
        if legend is not None:
            fixed.append(legend.get_window_extent(renderer))
        # Reference lines (the LPIPS null, the clean/contaminated cut, chance): a label
        # printed across a dashed line is hard to read, so they cost like a marker.
        rules = [ln.get_window_extent(renderer).padded(1.5) for ln in ax.lines]
        placed: list = []
        order = sorted(range(len(labels)), key=lambda i: (-markers[i].y0, markers[i].x0))
        for i in order:
            t = labels[i]
            # Lexicographic cost: (1) collisions with labels, other text, the legend or the
            # axes edge, (2) collisions with markers, (3) ambiguity (the label's centre
            # nearer another point than its own). A readable label beats an unambiguous one.
            best: tuple[tuple[float, float, int], tuple[float, float, str]] | None = None
            for cand in _LABEL_CANDIDATES:
                t.xyann = cand[:2]
                t.set_horizontalalignment(cand[2])
                bb = t.get_window_extent(renderer)
                hard = sum(_overlap(bb, o) for o in placed)
                hard += sum(_overlap(bb, f) for f in fixed)
                hard += bb.width * bb.height - _overlap(bb, frame)
                soft = sum(_overlap(bb, m) for m in markers)
                soft += sum(_overlap(bb, ln) for ln in rules)
                cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
                own = (cx - markers[i].x0 - half) ** 2 + (cy - markers[i].y0 - half) ** 2
                ambiguous = int(
                    any(
                        (cx - m.x0 - half) ** 2 + (cy - m.y0 - half) ** 2 < own
                        for j, m in enumerate(markers)
                        if j != i
                    )
                )
                cost = (hard, soft, ambiguous)
                if best is None or cost < best[0]:
                    best = (cost, cand)
                if cost == (0, 0, 0):
                    break
            assert best is not None
            t.xyann = best[1][:2]
            t.set_horizontalalignment(best[1][2])
            placed.append(t.get_window_extent(renderer))


def _metadata(ext: str) -> dict[str, str] | None:
    """Strip the creation timestamp matplotlib bakes into a PDF.

    These figures are tracked in ``docs/figures/``. With the default metadata every
    regeneration rewrites the PDF's CreationDate, so ``git status`` reports a change
    even when the plot is byte-identical, and the repo churns on a no-op re-run.
    """
    return {"CreationDate": None} if ext == "pdf" else None


def render_mdgc(
    panel: pd.DataFrame,
    out_dir: str | Path,
    *,
    stem: str = "audit_b_mdgc",
    title: str = "How much geometry must move before a metric outruns a mere repaint",
) -> list[Path]:
    """MDGC: the two rank correlations restated in **pixels**.

    A Spearman says how well a metric *orders* pairs. It cannot say how much geometry
    has to actually move before the metric reports something an appearance change would
    not have reported anyway. MDGC does, in physical units, and the two floors bracket
    it:

    - **relight** (filled): the mild floor, a per-channel illumination gain. This is the
      same *kind* of change as the multilum controls that define the panel's x-axis.
    - **albedo** (hollow): the harsh floor, all shading stripped. 4-16x stronger.

    The distance between a metric's two marks is the claim "this metric's sensitivity is
    bounded by how violent the appearance change it must see past is" -- which is the
    appearance-leak result, stated in pixels instead of in correlation. Metrics that
    never clear a floor at any renderable severity are pinned at the right edge as
    censored, not given a made-up finite number.

    LPIPS is drawn as the null on both floors: a geometric warp moves pixels, so an
    appearance metric detects it for free. A geometry metric to the RIGHT of the null
    needs more real geometry change than LPIPS does to say the same thing.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = panel[panel["group"] == "geometry"].copy()
    ref = panel[panel["metric"] == "pyiqa_lpips"]
    null_soft = float(ref["mdgc_px"].iloc[0]) if len(ref) else float("nan")
    null_hard = float(ref["mdgc_px_albedo"].iloc[0]) if len(ref) else float("nan")

    # Censored metrics have no finite MDGC. Park them on a dedicated tick beyond the
    # largest measured value rather than dropping them (they are the strongest failures)
    # or plotting them at some large finite number (which would be a fabricated
    # measurement).
    finite = pd.concat([d["mdgc_px"], d["mdgc_px_albedo"]]).replace([float("inf")], pd.NA).dropna()
    cap = float(finite.max()) * 2.2 if len(finite) else 1.0
    d["_soft"] = d["mdgc_px"].replace([float("inf")], cap)
    d["_hard"] = d["mdgc_px_albedo"].replace([float("inf")], cap)
    d = d.sort_values(["_hard", "_soft"], ascending=False)

    fig, ax = plt.subplots(figsize=(9.2, 5.6), facecolor=SURFACE)
    _style(ax)
    y = range(len(d))

    for yi, (_, r) in zip(y, d.iterrows(), strict=True):
        ax.plot(
            [r["_soft"], r["_hard"]],
            [yi, yi],
            color=GRID,
            linewidth=2.4,
            zorder=1,
            solid_capstyle="round",
        )
    ax.scatter(d["_soft"], y, s=52, marker="o", color=GEOM, zorder=3, label="vs relight floor")
    ax.scatter(
        d["_hard"],
        y,
        s=52,
        marker="o",
        facecolors="none",
        edgecolors=GEOM,
        linewidths=1.6,
        zorder=3,
        label="vs albedo floor (all shading stripped)",
    )

    for x, colour, style, lab in (
        (null_soft, APPEAR, "-", "LPIPS null (relight)"),
        (null_hard, APPEAR, "--", "LPIPS null (albedo)"),
    ):
        if x == x:  # not NaN
            ax.axvline(x, color=colour, linewidth=1.3, linestyle=style, zorder=2, label=lab)

    ax.set_yticks(list(y))
    ax.set_yticklabels([METRIC_INFO[m].short for m in d["metric"]], fontsize=8, color=INK)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("minimum detectable geometry change (px of measured GT flow)", fontsize=9)
    ax.set_xlim(0.3, cap * 1.35)
    ticks = [0.5, 1, 2, 5, 10, 20, 50, 100, cap]
    ax.set_xticks(ticks)
    ax.set_xticklabels([*[f"{t:g}" for t in ticks[:-1]], "never"], fontsize=8)
    ax.axvspan(cap * 0.72, cap * 1.35, color=TARGET_FILL, zorder=0)
    ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=12)
    # Rows are sorted best-first (top), so the top-right of the plane is empty by
    # construction: the metrics up there are the ones that fire early.
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK_2)

    written = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=200, facecolor=SURFACE, bbox_inches="tight", metadata=_metadata(ext))
        written.append(p)
    plt.close(fig)
    return written


def render(
    panel: pd.DataFrame,
    out_dir: str | Path,
    *,
    stem: str = "audit_b_panel",
    title: str = "Geometry metrics track light, or nothing",
) -> list[Path]:
    """Render the Audit B figure to PDF + PNG. Returns the written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    null_rho = float(panel["rho_flow_null"].dropna().iloc[0])

    fig = plt.figure(figsize=(9.2, 8.4), facecolor=SURFACE)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[2.05, 1.0],
        hspace=0.42,
        wspace=0.26,
        left=0.085,
        right=0.975,
        top=0.885,
        bottom=0.085,
    )
    ax = fig.add_subplot(gs[0, :])
    _style(ax)

    # --- the claim, as a region -------------------------------------------
    # xmin/xmax are AXES fractions, so they must be divided by the x-limit, not
    # passed as data coordinates.
    ax.axhspan(null_rho, 1.02, xmin=0, xmax=CLEAN_X / 1.06, facecolor=TARGET_FILL, zorder=0)
    ax.axhline(null_rho, color=INK_2, linewidth=1.0, linestyle=(0, (5, 3)), zorder=1)
    ax.axvline(CLEAN_X, color=INK_2, linewidth=1.0, linestyle=(0, (5, 3)), zorder=1)
    ax.text(
        CLEAN_X / 2,
        (null_rho + 1.02) / 2,
        "EMPTY  /  tracks geometry, ignores light",
        ha="center",
        va="center",
        fontsize=9,
        color=INK_2,
    )
    # Below the line, far left: the only corner of the plane with nothing in it.
    ax.text(
        0.015,
        null_rho - 0.014,
        f"appearance null (LPIPS, {null_rho:.2f})",
        ha="left",
        va="top",
        fontsize=7.4,
        color=INK_2,
    )
    ax.text(
        CLEAN_X - 0.012,
        0.015,
        "lighting-robust",
        ha="right",
        va="bottom",
        fontsize=7.4,
        color=INK_2,
    )
    ax.text(
        CLEAN_X + 0.012,
        0.015,
        "contaminated",
        ha="left",
        va="bottom",
        fontsize=7.4,
        color=INK_2,
    )

    _scatter(ax, panel, "rho_flow")
    ax.set_xlim(0, 1.06)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(
        "appearance sensitivity  ·  illum-ρ  (|Spearman| vs LPIPS on geometry-identical relight pairs)",
        fontsize=8.6,
        color=INK,
    )
    ax.set_ylabel(
        "geometry sensitivity  ·  ρ-flow\n(Spearman vs measured GT reprojection flow)",
        fontsize=8.6,
        color=INK,
    )
    ax.set_title(
        title,
        fontsize=13,
        color=INK,
        loc="left",
        pad=44,
        fontweight="semibold",
    )
    ax.text(
        0,
        1.012,
        "Every metric that tracks real geometry change also tracks lighting; every metric that "
        "ignores lighting is\nnearly blind to geometry. Nothing beats a pure appearance metric "
        "at geometry while staying lighting-robust.",
        transform=ax.transAxes,
        fontsize=8.4,
        color=INK_2,
        va="bottom",
        linespacing=1.5,
    )
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor=GEOM,
                markeredgecolor=GEOM,
                markersize=7,
                label="geometry metric (under audit)",
            ),
            Line2D(
                [],
                [],
                marker="^",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor=APPEAR,
                markersize=7,
                label="appearance metric (null model)",
            ),
        ],
        loc="lower right",
        frameon=False,
        fontsize=8,
        labelcolor=INK_2,
    )

    # --- robustness: the same x, two other geometry axes -------------------
    for col, (ycol, sub) in enumerate(
        [
            ("auroc_synthwarp", "synthetic warps (AUROC)"),
            ("auroc_changing_vs_preserving", "real editor edits (AUROC)"),
        ]
    ):
        axr = fig.add_subplot(gs[1, col])
        _style(axr)
        axr.axhline(0.5, color=INK_2, linewidth=0.9, linestyle=(0, (5, 3)), zorder=1)
        axr.axvline(CLEAN_X, color=GRID, linewidth=0.9, zorder=1)
        _scatter(axr, panel, ycol)
        axr.set_xlim(0, 1.02)
        axr.set_ylim(0.3, 1.02)
        axr.set_xlabel("illum-ρ", fontsize=8.2, color=INK)
        axr.set_ylabel("AUROC", fontsize=8.2, color=INK)
        axr.set_title(f"robustness: {sub}", fontsize=9.2, color=INK, loc="left", pad=6)
        axr.text(
            0.01,
            0.5,
            "chance",
            ha="left",
            va="bottom",
            fontsize=7,
            color=INK_2,
            transform=axr.get_yaxis_transform(),
        )

    _place_labels(fig)
    out = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=200, facecolor=SURFACE, metadata=_metadata(ext))
        out.append(p)
    plt.close(fig)
    return out


def render_locus(
    panel: pd.DataFrame, out_dir: str | Path, *, stem: str = "audit_b_locus"
) -> list[Path]:
    """The companion figure: *why* each metric false-positives.

    Splits the false-positive floor into the part an appearance model explains and
    the part it does not, which is the ``locus`` field of the failure cards:

      x = appearance-R^2 of the floor   (within-scene fit of the metric on LPIPS
                                         over the geometry-identical controls)
      y = false-positive rate           (fraction of those controls the metric
                                         scores at or above a MEDIAN real edit)

    High-x = the floor IS lighting: the estimator faithfully encoded an appearance
    change and the comparator counted it as geometry. Locus: **comparator**.
    Low-x with a high floor = the estimator is unstable: it flipped on a pair whose
    appearance change is unremarkable. Locus: **estimator**. The two failure
    families need different fixes, which is the point of separating them.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = panel[panel["group"] == "geometry"].dropna(
        subset=["appearance_r2", "fp_rate_vs_edit_median"]
    )

    fig, ax = plt.subplots(figsize=(7.4, 5.4), facecolor=SURFACE)
    _style(ax)
    ax.axvline(0.5, color=INK_2, linewidth=1.0, linestyle=(0, (5, 3)), zorder=1)
    ax.scatter(
        d["appearance_r2"],
        d["fp_rate_vs_edit_median"],
        s=46,
        marker="o",
        facecolors=GEOM,
        edgecolors=SURFACE,
        linewidths=1.6,
        zorder=3,
    )
    for _, r in d.iterrows():
        ax.annotate(
            METRIC_INFO[r["metric"]].short,
            (r["appearance_r2"], r["fp_rate_vs_edit_median"]),
            textcoords="offset points",
            xytext=(7, 3),
            fontsize=7.2,
            color=INK_2,
        )
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.02, max(0.42, float(d["fp_rate_vs_edit_median"].max()) * 1.15))
    ax.set_xlabel(
        "appearance-R²  of the false-positive floor   (within-scene fit on LPIPS)",
        fontsize=8.6,
        color=INK,
    )
    ax.set_ylabel(
        "false-positive rate\n(controls scoring ≥ a median real edit)",
        fontsize=8.6,
        color=INK,
    )
    ax.set_title(
        "Two failure families, and they need different fixes",
        fontsize=12,
        color=INK,
        loc="left",
        pad=34,
        fontweight="semibold",
    )
    ax.text(
        0,
        1.015,
        "left: lighting does not explain the error floor\nright: lighting explains the error floor",
        transform=ax.transAxes,
        fontsize=8.2,
        color=INK_2,
        va="bottom",
        linespacing=1.5,
    )
    fig.tight_layout()
    out = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=200, facecolor=SURFACE, metadata=_metadata(ext))
        out.append(p)
    plt.close(fig)
    return out


__all__ = ["render", "render_locus"]
