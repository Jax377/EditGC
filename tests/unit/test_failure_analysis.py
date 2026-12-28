"""Audit B analysis, against synthetic runs whose answer is known by construction.

The failure analysis is the instrument that produces thesis numbers, so it needs
the same treatment the metrics got in Audit A: not "the output looks plausible"
but "on a fixture where I know the answer, does it report the answer?".

The fixtures build two deliberately opposite metrics on identical control pairs:

- ``pidinet_edge_consistency`` is a pure LEAK metric, defined as an exact linear
  function of the appearance reference within each scene. Its false-positive floor
  is *entirely* appearance, so appearance-R^2 must come out ~1.0 and the locus must
  read ``comparator``.
- ``neurvps_vp_consistency`` is a pure NOISE metric, flat and uncorrelated with
  appearance except for one injected spike. Its R^2 must be ~0 and the spike must
  be the one row flagged ``unexplained``.

If the module ever stops distinguishing those two, the locus column of every
failure card is meaningless, and the tests below go red.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gconbench.eval.failure_analysis import (
    _auroc,
    false_positive_queue,
    geometry_sensitivity,
    load_run,
    mdgc,
    orient,
    panel,
    read_validity_mask,
    within_scene_rho,
)

SCENES = ["multilum/train/a", "multilum/train/b"]
N_ILLUM = 12


def _write_run(tmp: Path) -> Path:
    """A run with 2 scenes x 12 geometry-identical controls + 20 model edits."""
    rows = []
    manifest = []
    rng = np.random.default_rng(7)

    for si, scene in enumerate(SCENES):
        for k in range(N_ILLUM):
            pid = f"c{si}{k:02d}"
            manifest.append(
                {
                    "pair_id": pid,
                    "pair_kind": "real_real",
                    "input": {"path": f"{scene}/dir_0.jpg"},
                    "output": {"path": f"{scene}/dir_{k + 1}.jpg"},
                    "provenance": {
                        "scene_key": scene,
                        "control_polarity": "positive",
                        "ref_dir": "0",
                        "var_dir": str(k + 1),
                    },
                }
            )
            # The appearance axis: a clean lighting ladder, offset per scene so a
            # POOLED fit would be misled and only the within-scene fit is right.
            lpips = 0.05 + 0.03 * k + 0.4 * si
            rows.append((pid, "pyiqa_lpips", lpips))
            # LEAK metric: exactly linear in lpips within scene (slope differs per
            # scene, so only a per-scene fit recovers it).
            rows.append((pid, "pidinet_edge_consistency", 0.02 + (1.5 + si) * (lpips - 0.4 * si)))
            # NOISE metric: no appearance dependence, plus one big spike.
            spike = 20.0 if (si == 0 and k == 5) else 0.0
            rows.append((pid, "neurvps_vp_consistency", 2.0 + rng.normal(0, 0.05) + spike))

    for j in range(20):
        pid = f"e{j:02d}"
        manifest.append(
            {
                "pair_id": pid,
                "pair_kind": "model_edit",
                "input": {"path": f"{SCENES[j % 2]}/dir_0.jpg"},
                "output": {"path": f"gen/{j}.png"},
                "provenance": {
                    "scene_key": SCENES[j % 2],
                    "preset_category": "changing" if j % 2 else "preserving",
                    "preset_name": f"p{j}",
                    "provider_id": "mock",
                },
            }
        )
        rows.append((pid, "pyiqa_lpips", 0.3 + 0.01 * j))
        # Edits sit ABOVE the control floor for the leak metric, and BELOW the
        # noise metric's spike, so the two edit-percentiles are known.
        rows.append((pid, "pidinet_edge_consistency", 1.0 + 0.05 * j))
        rows.append((pid, "neurvps_vp_consistency", 3.0 + 0.1 * j))

    run = tmp / "runs" / "fixture"
    run.mkdir(parents=True)
    with open(run / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    pd.DataFrame(rows, columns=["pair_id", "metric", "value"]).assign(
        skipped=False, reason=""
    ).to_csv(run / "eval.csv", index=False)
    return run


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return _write_run(tmp_path)


# orientation


def test_orient_flips_only_higher_better_metrics() -> None:
    v = pd.Series([0.2, 0.8])
    # A drift metric is already "higher = more change".
    assert orient("pyiqa_lpips", v).tolist() == [0.2, 0.8]
    # SSIM is a similarity: higher = MORE similar, so it must be negated or every
    # downstream ranking (worst false positive, AUROC, percentile) inverts.
    assert orient("pyiqa_ssim", v).tolist() == [-0.2, -0.8]


def test_orient_rejects_unknown_metric() -> None:
    with pytest.raises(KeyError):
        orient("not_a_metric", pd.Series([1.0]))


# the appearance model: leak vs noise


def test_leak_metric_reads_as_comparator_locus(run_dir: Path) -> None:
    """A metric that IS a function of appearance must be caught as such."""
    run = load_run(run_dir)
    p = panel(run)
    leak = p[p["metric"] == "pidinet_edge_consistency"].iloc[0]
    assert leak["appearance_r2"] == pytest.approx(1.0, abs=1e-6)
    assert leak["illum_rho"] == pytest.approx(1.0, abs=1e-6)


def test_noise_metric_reads_as_estimator_locus(run_dir: Path) -> None:
    """A metric uncorrelated with appearance must NOT be blamed on appearance."""
    run = load_run(run_dir)
    p = panel(run)
    noise = p[p["metric"] == "neurvps_vp_consistency"].iloc[0]
    # The spike inflates total variance but is not appearance-aligned, so an
    # appearance model explains almost none of it.
    assert noise["appearance_r2"] < 0.35
    assert noise["illum_rho"] < 0.6


def test_within_scene_rho_is_not_fooled_by_between_scene_offset(run_dir: Path) -> None:
    """The per-scene offsets in the fixture would inflate a POOLED correlation.

    This is the reason every contamination number in the thesis is within-scene:
    pooling lets between-scene variance masquerade as an appearance effect.
    """
    run = load_run(run_dir)
    controls = run.controls
    ws = within_scene_rho(controls, "neurvps_vp_consistency", "pyiqa_lpips")
    wide = controls.pivot_table(index="pair_id", columns="metric", values="oriented")
    pooled = abs(wide["neurvps_vp_consistency"].corr(wide["pyiqa_lpips"], method="spearman"))
    assert ws < 0.6
    assert pooled > ws  # the pooled number is the misleading one


# the queue


def test_queue_ranks_worst_false_positive_first(run_dir: Path) -> None:
    run = load_run(run_dir)
    q = false_positive_queue(run, top_n=3)
    noise = q[q["metric"] == "neurvps_vp_consistency"].sort_values("rank_raw")
    top = noise.iloc[0]
    # The injected spike is scene a / dir_6, by construction the worst.
    assert top["rank_raw"] == 1
    assert top["scene"] == "multilum/train/a"
    assert top["var_dir"] == "6"
    assert top["value"] > 20.0


def test_spike_is_flagged_unexplained_and_leak_is_not(run_dir: Path) -> None:
    """The residual ranking must separate the two failure families.

    The spike is a false positive appearance cannot explain (estimator flip); the
    leak metric's false positives are all perfectly explained (comparator leak) and
    so must produce no unexplained rows at all.
    """
    run = load_run(run_dir)
    q = false_positive_queue(run, top_n=N_ILLUM * len(SCENES))
    spike = q[(q["metric"] == "neurvps_vp_consistency") & (q["var_dir"] == "6")].iloc[0]
    assert spike["fp_class"] == "unexplained"
    assert spike["resid_z"] > 2.0

    leak = q[q["metric"] == "pidinet_edge_consistency"]
    assert (leak["fp_class"] != "unexplained").all()


def test_edit_pct_is_the_fraction_of_edits_scored_more_consistent(run_dir: Path) -> None:
    """edit_pct is the claim that hurts, so pin its exact semantics.

    The noise metric's spike is 22.0; every one of the 20 edits reads 3.0-4.9. So
    a pair whose geometry is provably IDENTICAL outranks 100% of real edits.
    """
    run = load_run(run_dir)
    q = false_positive_queue(run, top_n=3)
    spike = q[(q["metric"] == "neurvps_vp_consistency") & (q["var_dir"] == "6")].iloc[0]
    assert spike["edit_pct"] == pytest.approx(1.0)

    # And the converse: the leak metric's controls all sit below every edit, so
    # its worst false positive outranks none of them.
    leak_worst = q[q["metric"] == "pidinet_edge_consistency"].sort_values("rank_raw").iloc[0]
    assert leak_worst["edit_pct"] == pytest.approx(0.0)


def test_queue_carries_both_rankings(run_dir: Path) -> None:
    run = load_run(run_dir)
    q = false_positive_queue(run, top_n=2)
    assert set(q["queued_by"]) <= {"raw", "residual", "both"}
    # Every queued row was queued by at least one of the two rankings.
    assert ((q["rank_raw"] <= 2) | (q["rank_resid"] <= 2)).all()


# the geometry axis


def test_geometry_sensitivity_recovers_a_monotone_response(tmp_path: Path) -> None:
    """rho_flow must be 1.0 for a metric that rises perfectly with measured flow."""
    run = tmp_path / "runs" / "hs"
    run.mkdir(parents=True)
    rows, man = [], []
    for i in range(20):
        pid = f"n{i:02d}"
        flow = float(i * 10)
        man.append(
            {
                "pair_id": pid,
                "pair_kind": "synth_synth",
                "input": {"path": "a.png"},
                "output": {"path": "b.png"},
                "provenance": {
                    "control_polarity": "negative",
                    "warp_magnitude": f"{flow:.4f}",
                    "hole_frac": "0.01",
                    "scene_key": "s",
                },
            }
        )
        rows.append((pid, "depth_anything_v2_consistency", flow * 0.001))  # monotone
        rows.append((pid, "pyiqa_ssim", 1.0 - flow * 0.001))  # monotone, but INVERTED unit
    with open(run / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in man:
            f.write(json.dumps(m) + "\n")
    pd.DataFrame(rows, columns=["pair_id", "metric", "value"]).assign(
        skipped=False, reason=""
    ).to_csv(run / "eval.csv", index=False)

    g = geometry_sensitivity(run).set_index("metric")["rho_flow"]
    assert g["depth_anything_v2_consistency"] == pytest.approx(1.0)
    # SSIM DROPS as geometry breaks; orientation must turn that into +1, not -1.
    # Getting this backwards would put every similarity metric on the wrong side
    # of the panel plot.
    assert g["pyiqa_ssim"] == pytest.approx(1.0)


# MDGC: minimum detectable geometry change
#
# A v2-shaped hypersim run: recomb POSITIVES (the same-domain appearance floor) plus
# flow-targeted NEGATIVES in bins. Four metrics with known-by-construction answers:
#
#   roma_warp     fires at 5 px   (clean, early detector)
#   pyiqa_ssim    fires at 10 px  (and is HIGHER-better, so it also pins orientation)
#   pidinet_edge  fires at 10 px  (but crosses the floor once at 2 px by luck --
#                                  the contiguity guard must refuse to award it 2)
#   neurvps_vp    never fires     (censored: blind at every renderable severity)
_BINS = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
_PER_BIN = 6
_N_FLOOR = 10

# metric -> (floor values, {bin: response}). Responses are the metric's RAW unit.
_MDGC_FIXTURE = {
    "roma_warp_consistency": (
        np.linspace(0.01, 0.05, _N_FLOOR),  # p95 ~ 0.048
        {2.0: 0.02, 5.0: 0.06, 10.0: 0.10, 20.0: 0.20, 40.0: 0.40, 80.0: 0.80},
    ),
    "pyiqa_ssim": (  # higher-better: a similarity, so it FALLS as geometry breaks
        np.linspace(0.95, 0.99, _N_FLOOR),  # oriented p95 ~ -0.951
        {2.0: 0.960, 5.0: 0.955, 10.0: 0.940, 20.0: 0.900, 40.0: 0.80, 80.0: 0.60},
    ),
    "pidinet_edge_consistency": (
        np.linspace(0.02, 0.10, _N_FLOOR),  # p95 ~ 0.096
        {2.0: 0.15, 5.0: 0.05, 10.0: 0.12, 20.0: 0.20, 40.0: 0.30, 80.0: 0.50},
    ),
    "neurvps_vp_consistency": (
        np.linspace(5.0, 15.0, _N_FLOOR),  # p95 ~ 14.5: a huge appearance floor
        {2.0: 2.0, 5.0: 3.0, 10.0: 4.0, 20.0: 5.0, 40.0: 6.0, 80.0: 8.0},
    ),
}


@pytest.fixture
def mdgc_run(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / "hs_v2"
    run.mkdir(parents=True)
    rows, man = [], []

    for j in range(_N_FLOOR):  # recomb positives: geometry identical, appearance moved
        pid = f"p{j:02d}"
        man.append(
            {
                "pair_id": pid,
                "pair_kind": "synth_synth",
                "input": {"path": "a.png"},
                "output": {"path": "b.png"},
                "provenance": {
                    "control_polarity": "positive",
                    "scene_key": "s",
                    "recipe": "intrinsic_relight",
                },
            }
        )
        for metric, (floor, _) in _MDGC_FIXTURE.items():
            rows.append((pid, metric, float(floor[j])))

    # The ALBEDO positives: the same frames with shading deleted. A far more violent
    # appearance change (10x here, 4-16x on the real data), so it sets a much harsher
    # floor. Pooling the two recipes would let it silently define MDGC for everyone.
    for j in range(_N_FLOOR):
        pid = f"pa{j:02d}"
        man.append(
            {
                "pair_id": pid,
                "pair_kind": "synth_synth",
                "input": {"path": "a.png"},
                "output": {"path": "b2.png"},
                "provenance": {
                    "control_polarity": "positive",
                    "scene_key": "s",
                    "recipe": "intrinsic_albedo",
                },
            }
        )
        for metric, (floor, _) in _MDGC_FIXTURE.items():
            v = float(floor[j])
            rows.append((pid, metric, 1.0 - (1.0 - v) / 10.0 if metric == "pyiqa_ssim" else v * 10))

    for b in (0.0, *_BINS):  # flow-targeted negatives, INCLUDING the identity anchors
        for j in range(_PER_BIN):
            pid = f"n{b:g}_{j}"
            # The alpha-0 anchor's MEASURED flow is not exactly 0: the forward splat
            # leaves a ~3e-4 px residue. A `warp_magnitude > 0` filter lets it through,
            # it forms a spurious bin whose median flow rounds to 0.000, and MDGC then
            # reports THAT as the answer. The anchors must be excluded on the designed
            # target instead.
            measured = 0.0003 if b == 0.0 else b
            man.append(
                {
                    "pair_id": pid,
                    "pair_kind": "synth_synth",
                    "input": {"path": "a.png"},
                    "output": {"path": "c.png"},
                    "provenance": {
                        "control_polarity": "negative",
                        "warp_magnitude": f"{measured:.4f}",
                        "flow_target": f"{b:.4f}",
                        "hole_frac": "0.02",
                        "hole_frac_base": "0.01",
                        "hole_frac_excess": "0.01",
                        "scene_key": "s",
                    },
                }
            )
            for metric, (_, resp) in _MDGC_FIXTURE.items():
                # At the anchor the metric reads its sky-hole artifact, which for the
                # leak-prone metrics already sits ABOVE their relight floor. If the
                # anchors are not excluded, that alone hands them an MDGC of ~0.
                v = resp.get(b, 0.20 if metric == "pidinet_edge_consistency" else 0.0)
                rows.append((pid, metric, float(v)))

    with open(run / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in man:
            f.write(json.dumps(m) + "\n")
    pd.DataFrame(rows, columns=["pair_id", "metric", "value"]).assign(
        skipped=False, reason=""
    ).to_csv(run / "eval.csv", index=False)
    return run


def test_mdgc_reports_the_flow_at_which_each_metric_clears_its_floor(mdgc_run: Path) -> None:
    g = mdgc(mdgc_run).set_index("metric")
    assert g.loc["roma_warp_consistency", "mdgc_px"] == pytest.approx(5.0)
    # A similarity metric FALLS as geometry breaks; orientation must be applied
    # before comparing to the floor, or every higher-better metric reads as censored.
    assert g.loc["pyiqa_ssim", "mdgc_px"] == pytest.approx(10.0)


def test_mdgc_ignores_a_lucky_low_bin(mdgc_run: Path) -> None:
    # pidinet crosses its floor at 2 px and falls back under at 5 px. Awarding it
    # 2 px would be reading noise as sensitivity: MDGC is the start of the top
    # CONTIGUOUS above-floor run, so the honest answer is 10.
    g = mdgc(mdgc_run).set_index("metric")
    assert g.loc["pidinet_edge_consistency", "mdgc_px"] == pytest.approx(10.0)


def test_mdgc_floor_is_the_relight_recipe_not_the_albedo_one(mdgc_run: Path) -> None:
    # Pooling the recipes lets the harsh albedo control set everyone's floor, which
    # censors metrics that are in fact perfectly sensitive under a plausible lighting
    # change. The default floor must therefore be the RELIGHT positives alone.
    soft = mdgc(mdgc_run).set_index("metric")
    hard = mdgc(mdgc_run, floor_recipe="intrinsic_albedo").set_index("metric")
    pooled = mdgc(mdgc_run, floor_recipe=None).set_index("metric")

    # The SAME metric needs 5 px of real geometry change to outrun a relight, but
    # 80 px to outrun an albedo strip. Its sensitivity is not a property of the metric
    # alone: it is bounded by how violent the appearance change it must see past is.
    # Collapsing these into one number hides exactly that.
    assert soft.loc["roma_warp_consistency", "mdgc_px"] == pytest.approx(5.0)
    assert hard.loc["roma_warp_consistency", "mdgc_px"] == pytest.approx(80.0)
    # pidinet cannot clear the albedo floor at ANY renderable severity.
    assert bool(hard.loc["pidinet_edge_consistency", "censored"]) is True
    # Pooling is NOT a neutral middle: albedo dominates the p95 and drags the floor up.
    assert (
        pooled.loc["roma_warp_consistency", "floor_p95"]
        > soft.loc["roma_warp_consistency", "floor_p95"]
    )
    # Each floor is fit on its own recipe only.
    assert soft.loc["roma_warp_consistency", "n_floor"] == _N_FLOOR
    assert hard.loc["roma_warp_consistency", "n_floor"] == _N_FLOOR


def test_panel_reports_both_floors(mdgc_run: Path, run_dir: Path) -> None:
    p = panel(load_run(run_dir), hypersim_dir=mdgc_run).set_index("metric")
    assert p.loc["pidinet_edge_consistency", "mdgc_px"] == pytest.approx(10.0)
    assert bool(p.loc["pidinet_edge_consistency", "censored_albedo"]) is True
    # The gap between the two columns is the claim "this metric's sensitivity is
    # bounded by how violent the appearance change is". It must be visible on the
    # panel, not collapsed into one number.
    assert (
        p.loc["pidinet_edge_consistency", "mdgc_floor_p95_albedo"]
        > p.loc["pidinet_edge_consistency", "mdgc_floor_p95"]
    )
    # ...and the panel's OWN floor (multilum controls) must survive the merge intact,
    # rather than being silently suffixed by the collision with mdgc's floor column.
    assert np.isfinite(p.loc["pidinet_edge_consistency", "floor_p95"])


def test_mdgc_excludes_the_identity_anchors(mdgc_run: Path) -> None:
    """The alpha-0 anchors are the zero of the ladder, not a severity.

    Their measured flow is a ~3e-4 px splat residue, so a ``warp_magnitude > 0`` guard
    does not exclude them; they form a bin whose median flow rounds to 0.000. And their
    metric reading is not zero either -- the warped output has black holes where the GT
    depth is invalid, and an edge metric sees those hole boundaries. Left in, pidinet
    (whose anchor reading here is 0.20, above its 0.096 floor) would be handed an MDGC
    of 0 px: "detects geometry change with no geometry change".
    """
    g = mdgc(mdgc_run).set_index("metric")
    assert g.loc["pidinet_edge_consistency", "mdgc_px"] == pytest.approx(10.0)
    assert (g["mdgc_px"].dropna() > 0.0).all()


def test_mdgc_censors_a_metric_that_never_clears_its_floor(mdgc_run: Path) -> None:
    # neurvps' appearance floor swamps its geometry response at every severity we
    # can render. That must read as censored, not as a large finite number: we have
    # not measured where it fires, we have shown it does not fire here.
    g = mdgc(mdgc_run).set_index("metric")
    assert np.isinf(g.loc["neurvps_vp_consistency", "mdgc_px"])
    assert bool(g.loc["neurvps_vp_consistency", "censored"]) is True
    assert bool(g.loc["roma_warp_consistency", "censored"]) is False


def test_low_flow_band_is_reported_separately(mdgc_run: Path) -> None:
    # The subtle regime (<=20 px) is the one the thesis claim is about. It must be
    # computed on its own points, not inherited from the pooled 0-500 px range.
    g = geometry_sensitivity(mdgc_run).set_index("metric")
    # rho_flow DOES keep the identity anchors: flow 0 is the bottom of the ladder and a
    # metric is supposed to sit at its floor there. Only MDGC excludes them (they are
    # not a severity). Bins 0,2,5,10,20 are <= LOW_FLOW_PX; all 7 are in the full set.
    assert g.loc["roma_warp_consistency", "n_flow_low"] == 5 * _PER_BIN
    assert g.loc["roma_warp_consistency", "n_flow"] == (len(_BINS) + 1) * _PER_BIN
    assert g.loc["roma_warp_consistency", "rho_flow_lowflow"] == pytest.approx(1.0)
    # neurvps rises with flow too -- weakly, but monotonically. rho cannot tell that
    # its response is buried under its own appearance floor; only MDGC can. This is
    # exactly why the two statistics are both reported.
    assert g.loc["neurvps_vp_consistency", "rho_flow_lowflow"] == pytest.approx(1.0)


def test_lowhole_filter_keys_off_disocclusion_not_sky(tmp_path: Path) -> None:
    """The hole robustness check must drop DISOCCLUDED pairs, not sky-heavy ones.

    Raw ``hole_frac`` counts pixels with invalid depth (sky), which are unsplattable
    at every alpha -- including zero, where no geometry has moved at all. Filtering on
    it therefore discards pairs for having sky and retains pairs that really are
    disoccluded, which is the opposite of what the check is for.

    Fixture: every pair has a big raw hole (0.60, nearly all of it sky) but a tiny
    disocclusion (0.02). A raw-hole filter keeps NONE of them; the correct filter
    keeps all.
    """
    run = tmp_path / "runs" / "hs"
    run.mkdir(parents=True)
    rows, man = [], []
    for i in range(20):
        pid = f"n{i:02d}"
        flow = float(i + 1)
        man.append(
            {
                "pair_id": pid,
                "pair_kind": "synth_synth",
                "input": {"path": "a.png"},
                "output": {"path": "b.png"},
                "provenance": {
                    "control_polarity": "negative",
                    "warp_magnitude": f"{flow:.4f}",
                    "hole_frac": "0.6000",  # mostly sky
                    "hole_frac_base": "0.5800",
                    "hole_frac_excess": "0.0200",  # barely disoccluded
                    "scene_key": "s",
                },
            }
        )
        rows.append((pid, "depth_anything_v2_consistency", flow * 0.001))
    with open(run / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in man:
            f.write(json.dumps(m) + "\n")
    pd.DataFrame(rows, columns=["pair_id", "metric", "value"]).assign(
        skipped=False, reason=""
    ).to_csv(run / "eval.csv", index=False)

    g = geometry_sensitivity(run).set_index("metric")
    # All 20 survive the low-hole check, because none is actually disoccluded.
    # Under the old raw-hole rule every one would have been thrown away as NaN.
    assert g.loc["depth_anything_v2_consistency", "rho_flow_lowhole"] == pytest.approx(1.0)


def test_auroc_matches_hand_computed_value() -> None:
    assert _auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
    assert _auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == pytest.approx(0.0)
    # Ties count as half, so a metric that reports one constant is exactly chance.
    assert _auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.5)


def test_skipped_cells_never_become_values(run_dir: Path) -> None:
    """A skipped metric must vanish, not read as 0.0.

    spatial_relation honestly skips on <2 objects; if a skip leaked into the frame
    as a zero it would look like a perfect floor and the metric would appear to be
    the cleanest in the panel.
    """
    ev = pd.read_csv(run_dir / "eval.csv")
    ev = pd.concat(
        [
            ev,
            pd.DataFrame(
                [
                    {
                        "pair_id": "c000",
                        "metric": "spatial_relation_consistency",
                        "value": "",
                        "skipped": True,
                        "reason": "<2 objects",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    ev.to_csv(run_dir / "eval.csv", index=False)
    run = load_run(run_dir)
    assert "spatial_relation_consistency" not in set(run.cells["metric"])


# the validity mask


def test_validity_mask_excludes_only_edits_and_never_flatters(
    run_dir: Path, tmp_path: Path
) -> None:
    """Masking invalid generations must make the metrics look WORSE, not better.

    This is the honesty property of the whole QC exercise. Invalid cells (an editor
    returning an unrelated image) sit HIGH in the edit distribution, so they raise
    the bar that a false positive has to clear, which flatters the metric. Dropping
    them can only push a metric's false-positive rate UP.

    If a future refactor ever makes exclusion *lower* an FP-rate, the mask has
    started removing genuine edits instead of broken ones, and the reported numbers
    become self-serving. That is the failure this test exists to catch.
    """
    run = load_run(run_dir)
    edits = run.edits[run.edits["metric"] == "neurvps_vp_consistency"]
    # The invalid cells are the loudest ones, exactly as in the real data.
    worst = edits.nlargest(6, "oriented")["pair_id"].tolist()

    mask = tmp_path / "invalid.json"
    mask.write_text(
        json.dumps({"run_id": "fixture", "cells": {p: {} for p in worst}}), encoding="utf-8"
    )
    excluded = read_validity_mask(mask)
    assert excluded == set(worst)

    masked = load_run(run_dir, exclude=excluded)
    # Controls are photographs, never generations: the mask must not touch them.
    assert len(masked.controls) == len(run.controls)
    assert set(masked.edits["pair_id"]).isdisjoint(excluded)

    before = panel(run).set_index("metric")["fp_rate_vs_edit_median"]
    after = panel(masked).set_index("metric")["fp_rate_vs_edit_median"]
    for m in ("neurvps_vp_consistency", "pidinet_edge_consistency"):
        assert after[m] >= before[m] - 1e-9, (
            f"{m}: masking LOWERED the false-positive rate "
            f"({before[m]:.3f} -> {after[m]:.3f}); the mask is removing real edits"
        )


# Population guard: the ladder was fixed after it was scored. A score file of
# the old population has rows for pairs that are gone and none for pairs that are new.


def _add_new_negative(run: Path, pid: str = "new_0", target: float = 20.0) -> None:
    """Append one negative to the manifest WITHOUT scoring it (the new anchor's rung)."""
    row = {
        "pair_id": pid,
        "pair_kind": "synth_synth",
        "input": {"path": "a.png"},
        "output": {"path": "d.png"},
        "provenance": {
            "control_polarity": "negative",
            "warp_magnitude": f"{target:.4f}",
            "flow_target": f"{target:.4f}",
            "hole_frac": "0.02",
            "hole_frac_base": "0.01",
            "hole_frac_excess": "0.01",
            "scene_key": "s",
        },
    }
    with open(run / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def test_ladder_metric_that_lacks_a_manifest_pair_is_refused_not_read_partially(
    mdgc_run: Path,
) -> None:
    before = geometry_sensitivity(mdgc_run).set_index("metric")
    assert (before["n_missing_flow"] == 0).all() and before["rho_flow"].notna().all()

    _add_new_negative(mdgc_run)  # the fixed population has a pair the July file never scored
    g = geometry_sensitivity(mdgc_run).set_index("metric")
    assert (g["n_missing_flow"] == 1).all()
    assert g[["rho_flow", "rho_flow_lowflow", "rho_flow_lowsky"]].isna().all().all()
    m = mdgc(mdgc_run).set_index("metric")
    assert (m["n_missing_mdgc"] == 1).all()
    assert m["mdgc_px"].isna().all() and not m["censored"].any()


def _rescore_roma(run: Path, drop: str | None = None, error_on: str | None = None) -> None:
    """Write _eval/eval_retest.csv: roma only, every July value times 1.5 (so a re-scored
    cell is recognisable), the new pair, and a leftover row of a pair that is no longer in
    the manifest. `drop` omits one pair; `error_on` makes one pair an exception row."""
    old = pd.read_csv(run / "eval.csv")
    roma = old[old.metric == "roma_warp_consistency"].assign(value=lambda d: d.value * 1.5)
    extra = pd.DataFrame(
        [
            dict(pair_id="new_0", metric="roma_warp_consistency", value=0.30),
            dict(pair_id="removed_0", metric="roma_warp_consistency", value=99.0),
        ]
    ).assign(skipped=False, reason="")
    out = pd.concat([roma, extra])
    if drop:
        out = out[out.pair_id != drop]
    if error_on:
        hit = out.pair_id == error_on
        out.loc[hit, "value"] = float("nan")
        out.loc[hit, "skipped"] = True
        out.loc[hit, "reason"] = "error: OutOfMemoryError: CUDA out of memory"
    (run / "_eval").mkdir(exist_ok=True)
    out.to_csv(run / "_eval" / "eval_retest.csv", index=False)


RETEST_ONLY = ("_eval/eval_retest.csv",)


def test_rescored_file_alone_gives_the_new_cells_and_old_rows_never_count(mdgc_run: Path) -> None:
    _add_new_negative(mdgc_run)
    _rescore_roma(mdgc_run)
    g = geometry_sensitivity(mdgc_run, eval_globs=RETEST_ONLY).set_index("metric")
    assert list(g.index) == ["roma_warp_consistency"]  # nothing else was re-scored
    assert g.loc["roma_warp_consistency", "n_missing_flow"] == 0
    assert g.loc["roma_warp_consistency", "n_flow"] == (len(_BINS) + 1) * _PER_BIN + 1
    assert g.loc["roma_warp_consistency", "rho_flow"] > 0.9  # 99.0 never entered
    cells = load_run(mdgc_run, eval_globs=RETEST_ONLY).cells.set_index("pair_id")
    july = pd.read_csv(mdgc_run / "eval.csv")
    july = july[july.metric == "roma_warp_consistency"].set_index("pair_id").value
    assert cells.loc["n5_0", "value"] == pytest.approx(1.5 * july["n5_0"])  # the re-scored cell
    assert "removed_0" not in cells.index


def test_rescore_that_lacks_a_shared_pair_is_refused(mdgc_run: Path) -> None:
    """The pair exists in July's file; that must not rescue a re-score that lacks it."""
    _add_new_negative(mdgc_run)
    _rescore_roma(mdgc_run, drop="n5_0")
    g = geometry_sensitivity(mdgc_run, eval_globs=RETEST_ONLY).set_index("metric")
    assert g.loc["roma_warp_consistency", "n_missing_flow"] == 1
    assert np.isnan(g.loc["roma_warp_consistency", "rho_flow"])
    m = mdgc(mdgc_run, eval_globs=RETEST_ONLY).set_index("metric")
    assert np.isnan(m.loc["roma_warp_consistency", "mdgc_px"])


def test_an_exception_row_is_not_a_score(mdgc_run: Path) -> None:
    """The runner writes a metric exception as skipped=True, reason 'error: ...'. The pair
    was never scored: the metric is refused, exactly as if the row were absent."""
    _add_new_negative(mdgc_run)
    _rescore_roma(mdgc_run, error_on="n5_0")
    g = geometry_sensitivity(mdgc_run, eval_globs=RETEST_ONLY).set_index("metric")
    assert g.loc["roma_warp_consistency", "n_missing_flow"] == 1
    assert np.isnan(g.loc["roma_warp_consistency", "rho_flow"])


def test_a_later_exception_row_is_not_papered_over_by_an_earlier_value(mdgc_run: Path) -> None:
    """Two files, the later one wins the cell. If the later row is an exception, the cell
    is unscored; the earlier file's value must not silently take its place."""
    _add_new_negative(mdgc_run)
    _rescore_roma(mdgc_run, error_on="n5_0")
    both = ("eval*.csv", "_eval/eval_retest.csv")
    g = geometry_sensitivity(mdgc_run, eval_globs=both).set_index("metric")
    assert g.loc["roma_warp_consistency", "n_missing_flow"] == 1
    assert np.isnan(g.loc["roma_warp_consistency", "rho_flow"])


def test_a_skipped_cell_is_a_row_so_the_metric_is_not_refused(mdgc_run: Path) -> None:
    _add_new_negative(mdgc_run)
    old = pd.read_csv(mdgc_run / "eval.csv")
    skip = pd.DataFrame(
        [dict(pair_id="new_0", metric="neurvps_vp_consistency", value="", skipped=True, reason="x")]
    )
    pd.concat([old, skip]).to_csv(mdgc_run / "eval.csv", index=False)
    g = geometry_sensitivity(mdgc_run).set_index("metric")
    assert g.loc["neurvps_vp_consistency", "n_missing_flow"] == 0
    assert np.isfinite(g.loc["neurvps_vp_consistency", "rho_flow"])
    assert g.loc["roma_warp_consistency", "n_missing_flow"] == 1


def _add_removed_metric(run_dir: Path) -> int:
    """Cells of a metric that was removed from the code (no METRIC_INFO entry), as the
    July eval files of multilum_test still hold them."""
    ev = pd.read_csv(run_dir / "eval.csv")
    ids = sorted(ev["pair_id"].unique())
    extra = pd.DataFrame(
        dict(
            pair_id=ids,
            metric="deeplsd_line_field_consistency",
            value=0.5,
            skipped=False,
            reason="",
        )
    )
    pd.concat([ev, extra]).to_csv(run_dir / "eval.csv", index=False)
    return len(ids)


def test_load_run_skips_an_unregistered_metric_and_says_so(run_dir: Path, capsys) -> None:
    before = load_run(run_dir)
    n = _add_removed_metric(run_dir)
    run = load_run(run_dir)
    assert run.skipped_metrics == {"deeplsd_line_field_consistency": n}
    assert "deeplsd_line_field_consistency" not in run.metrics()
    assert "deeplsd_line_field_consistency" not in run.scored
    assert run.metrics() == before.metrics()
    pd.testing.assert_frame_equal(
        run.cells.reset_index(drop=True), before.cells.reset_index(drop=True)
    )
    err = capsys.readouterr().err
    assert "skipped" in err and f"deeplsd_line_field_consistency ({n})" in err


def test_load_run_strict_still_refuses_an_unregistered_metric(run_dir: Path) -> None:
    _add_removed_metric(run_dir)
    with pytest.raises(KeyError, match="deeplsd_line_field_consistency"):
        load_run(run_dir, strict_metrics=True)


def test_a_run_without_unregistered_metrics_skips_nothing(run_dir: Path, capsys) -> None:
    assert load_run(run_dir).skipped_metrics == {}
    assert "skipped" not in capsys.readouterr().err


def test_panel_carries_the_missing_counts(mdgc_run: Path, run_dir: Path) -> None:
    _add_new_negative(mdgc_run)
    p = panel(load_run(run_dir), hypersim_dir=mdgc_run).set_index("metric")
    assert p.loc["pidinet_edge_consistency", "n_missing_flow"] == 1
    assert np.isnan(p.loc["pidinet_edge_consistency", "rho_flow"])
    assert np.isnan(p.loc["pidinet_edge_consistency", "mdgc_px"])


def test_failures_command_skips_an_axis_given_as_empty_string(
    run_dir: Path, tmp_path: Path
) -> None:
    """`--hypersim ''` and `--synthwarp ''` skip those axes (the help says so); the empty
    string must not reach the panel as a path."""
    from gconbench.eval.calibrate_cli import main

    _add_removed_metric(run_dir)
    out = tmp_path / "auditB"
    rc = main(
        ["failures", "--run", str(run_dir), "--hypersim", "", "--synthwarp", "", "--out", str(out)]
    )
    assert rc == 0
    p = pd.read_csv(out / "panel.csv")
    assert "deeplsd_line_field_consistency" not in set(p["metric"])
    assert "rho_flow" not in p.columns and "auroc_synthwarp" not in p.columns
