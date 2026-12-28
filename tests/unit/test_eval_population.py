"""Population guard for readers of per-pair score files.

A score file written before a population fix holds rows of pairs that are gone and lacks
rows of pairs that are new. A reader must (a) keep only the pairs of the current manifest
and (b) refuse when a pair of the current manifest has no score row, instead of computing
its statistic on a silently smaller population. The fixture is the smallest such case:
one removed pair and one new pair.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from gconbench.eval.population import (
    PopulationError,
    join_population,
    manifest_pair_ids,
    missing_pairs,
    require_population,
)


@pytest.fixture
def manifest(tmp_path):
    """The current manifest: a and b were always there, `new` replaced `removed`."""
    path = tmp_path / "manifest.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for pid in ("a", "b", "new"):
            fh.write(json.dumps({"pair_id": pid, "provenance": {"scene": "s"}}) + "\n")
        fh.write("\n")  # a trailing blank line is not a pair
    return path


def test_manifest_pair_ids_keeps_order_and_skips_blank_lines(manifest):
    assert manifest_pair_ids(manifest) == ["a", "b", "new"]


def test_old_score_file_is_refused_because_the_new_pair_has_no_row(manifest):
    old = pd.DataFrame({"pair_id": ["a", "b", "removed"], "value": [1.0, 2.0, 99.0]})
    ids = manifest_pair_ids(manifest)
    assert missing_pairs(old.pair_id, ids) == ["new"]
    with pytest.raises(PopulationError, match=r"1 of 3 .*no score row.*new"):
        join_population(old, ids, "old.csv")


def test_complete_score_file_is_joined_and_the_removed_pair_never_passes(manifest):
    rescored = pd.DataFrame(
        {"pair_id": ["removed", "new", "a", "b"], "value": [99.0, 3.0, 1.0, 2.0]}
    )
    out = join_population(rescored, manifest_pair_ids(manifest), "rescored.csv")
    assert list(out.pair_id) == ["new", "a", "b"]  # the file's own order, minus `removed`
    assert out.value.sum() == 6.0


def test_join_works_on_a_pair_id_index_too(manifest):
    rescored = pd.DataFrame(
        {"value": [99.0, 3.0, 1.0, 2.0]},
        index=pd.Index(["removed", "new", "a", "b"], name="pair_id"),
    )
    out = join_population(rescored, manifest_pair_ids(manifest), "rescored.csv")
    assert list(out.index) == ["new", "a", "b"]


def test_require_population_names_the_file_and_the_count():
    require_population(["a", "b"], ["a", "b"], "x.csv")  # complete: no error
    with pytest.raises(PopulationError) as exc:
        require_population(["a"], ["a", "b", "c"], "runs/x.csv metric m")
    assert "runs/x.csv metric m" in str(exc.value)
    assert "2 of 3" in str(exc.value)
    assert exc.value.missing == ["b", "c"]


def _eval_csv(tmp_path, cells):
    path = tmp_path / "eval.csv"
    pd.DataFrame(cells, columns=["pair_id", "metric", "value", "skipped", "reason"]).to_csv(
        path, index=False
    )
    return path


def test_metric_values_reads_one_metric_on_the_population(tmp_path):
    from gconbench.eval.population import metric_values

    path = _eval_csv(
        tmp_path,
        [
            ("a", "pyiqa_lpips", 0.1, False, ""),
            ("b", "pyiqa_lpips", 0.2, False, ""),
            ("new", "pyiqa_lpips", 0.3, False, ""),
            ("removed", "pyiqa_lpips", 9.0, False, ""),
            ("a", "other", 5.0, False, ""),
        ],
    )
    got = metric_values(path, "pyiqa_lpips", ["new", "a"])  # a sample of the population
    assert got.to_dict() == {"new": 0.3, "a": 0.1}
    assert list(got.index) == ["new", "a"]  # the order asked for


def test_metric_values_refuses_a_pair_without_a_row_and_drops_a_skipped_one(tmp_path):
    from gconbench.eval.population import metric_values

    path = _eval_csv(
        tmp_path,
        [("a", "pyiqa_lpips", 0.1, False, ""), ("b", "pyiqa_lpips", "", True, "why")],
    )
    assert metric_values(path, "pyiqa_lpips", ["a", "b"]).to_dict() == {"a": 0.1}
    with pytest.raises(PopulationError, match=r"metric pyiqa_lpips.*1 of 3"):
        metric_values(path, "pyiqa_lpips", ["a", "b", "new"])


# Distinguish metric exceptions from unsupported inputs.
# The incremental runner writes an exception as skipped=True with reason "error: ...".
# That pair was never scored. Only a deliberate skip (the metric declared the pair out of
# its scope) counts as a row.
def test_an_error_row_is_not_an_answer_and_a_deliberate_skip_is(tmp_path):
    from gconbench.eval.population import answered, metric_values

    df = pd.DataFrame(
        [
            ("a", "m", 0.1, False, ""),
            ("b", "m", float("nan"), True, "only 1 matched object(s); need >=2"),
            ("c", "m", float("nan"), True, "error: OutOfMemoryError: CUDA out of memory"),
        ],
        columns=["pair_id", "metric", "value", "skipped", "reason"],
    )
    assert list(answered(df)) == [True, True, False]
    path = tmp_path / "eval.csv"
    df.to_csv(path, index=False)
    assert metric_values(path, "m", ["a", "b"]).to_dict() == {"a": 0.1}
    with pytest.raises(PopulationError, match=r"1 of 3 .*no score row.*'c'"):
        metric_values(path, "m", ["a", "b", "c"])


def test_answered_works_on_the_runner_s_string_and_bool_columns():
    from gconbench.eval.population import answered

    as_read_from_csv = pd.DataFrame(
        dict(skipped=["True", "False", "true"], reason=["error: x", "error: y", "why"])
    )
    assert list(answered(as_read_from_csv)) == [False, True, True]
    no_reason_column = pd.DataFrame(dict(skipped=[True, False]))
    assert list(answered(no_reason_column)) == [True, True]


def test_join_refuses_a_pair_that_appears_twice():
    twice = pd.DataFrame({"pair_id": ["a", "b", "a"], "value": [1.0, 2.0, 3.0]})
    with pytest.raises(PopulationError, match="appear more than once"):
        join_population(twice, ["a", "b"], "probe.csv")


def test_require_sha256_and_require_no_scenes(tmp_path):
    import hashlib

    from gconbench.eval.population import require_no_scenes, require_sha256

    path = tmp_path / "manifest.jsonl"
    rows = [
        {"pair_id": "a", "provenance": {"scene": "kept"}},
        {"pair_id": "b", "provenance": {"scene": "dropped_scene"}},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    good = hashlib.sha256(path.read_bytes()).hexdigest()
    require_sha256(path, good, "ladder")
    with pytest.raises(PopulationError, match="is not the fixed population"):
        require_sha256(path, "0" * 64, "ladder")
    require_no_scenes(path, ["another"], "tier")
    with pytest.raises(PopulationError, match=r"1 row.*dropped_scene"):
        require_no_scenes(path, ["dropped_scene"], "tier")


# labels belong to the manifest, scores to the score file
def test_scores_get_the_labels_of_the_manifest_not_the_ones_they_were_scored_with(tmp_path):
    from gconbench.eval.population import manifest_labels, with_manifest_labels

    path = tmp_path / "manifest.jsonl"
    rows = [
        {
            "pair_id": pid,
            "provenance": {
                "scene": "s1",
                "scene_key": "scannetpp_pairs/s1",
                "control_polarity": "negative",
                "flow_target": "20.0000",
                "warp_magnitude": wm,
                "hole_frac_base": "0.0100",
            },
        }
        for pid, wm in (("a", "19.5000"), ("b", "21.2500"))
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    labels = manifest_labels(path)
    assert (
        labels.loc["b", "warp_magnitude"] == 21.25
        and labels.loc["a", "scene"] == "scannetpp_pairs/s1"
    )

    stale = pd.DataFrame(
        {"warp_magnitude": [18.0, 22.0], "flow_target": [20.0, 20.0], "disp_med_conf": [0.1, 0.2]},
        index=pd.Index(["a", "b"], name="pair_id"),
    )
    out = with_manifest_labels(stale, labels, "probe.csv")
    assert list(out.warp_magnitude) == [19.5, 21.25]  # the manifest decides
    assert list(out.disp_med_conf) == [0.1, 0.2]  # the scores are kept
    assert list(out.hole_frac_base) == [0.01, 0.01]  # a label the file never had


def test_a_pair_without_finite_labels_in_the_manifest_is_refused():
    from gconbench.eval.population import labels_from_rows, with_manifest_labels

    labels = labels_from_rows(
        [
            {
                "pair_id": "a",
                "provenance": {"flow_target": "0", "warp_magnitude": "0", "hole_frac_base": "0"},
            },
            {"pair_id": "b", "provenance": {"flow_target": "20"}},  # no measured flow
        ]
    )
    scores = pd.DataFrame({"disp_med_conf": [0.1, 0.2]}, index=pd.Index(["a", "b"], name="pair_id"))
    with pytest.raises(PopulationError, match="1 of 2 pairs have no finite labels"):
        with_manifest_labels(scores, labels, "probe.csv")
    assert list(with_manifest_labels(scores.loc[["a"]], labels, "probe.csv").warp_magnitude) == [
        0.0
    ]
