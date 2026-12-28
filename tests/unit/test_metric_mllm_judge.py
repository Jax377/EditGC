"""Tests for the MLLM geometry-preservation judge.

The judge calls a cloud VLM, so the heavy path is not run in CI. We test the
properties, the score-parsing helper, and that it skips gracefully when
the SDK / auth is unavailable.
"""

from __future__ import annotations

from gconbench.metrics.mllm_judge import MLLMGeometryJudge, _parse_score
from gconbench.schema import CanonicalPair


def test_mllm_judge_properties() -> None:
    m = MLLMGeometryJudge(device="cpu")
    assert m.requires == frozenset()
    assert m.supported_devices is None
    assert m.name == "mllm_geometry_judge"
    assert m._backend == "qwen"  # local reproducible default
    assert m._overlay is False  # overlay was dropped (hurt every model at scale)


def test_mllm_judge_backend_validation() -> None:
    import pytest

    with pytest.raises(ValueError):
        MLLMGeometryJudge(device="cpu", backend="bogus")


def test_parse_score() -> None:
    assert _parse_score('{"geometry_preservation": 100, "reason": "x"}') == 100
    assert _parse_score('```json {"geometry_preservation": 0, "reason": "y"} ```') == 0
    assert _parse_score("geometry_preservation = 73") == 73
    assert _parse_score("score is 250") == 100  # clamped
    assert _parse_score("no number here") is None


def test_mllm_judge_gemini_skips_without_project(
    synthetic_pair: CanonicalPair, monkeypatch
) -> None:
    monkeypatch.delenv("GCONBENCH_VERTEX_PROJECT", raising=False)
    res = MLLMGeometryJudge(device="cpu", backend="gemini", project=None)(synthetic_pair)
    assert res.skipped and res.skip_reason
