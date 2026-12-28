"""Smoke + discrimination test for DINO-ViT Structure Distance.

Heavy: loads DINOv2-small (weights download once into external/cache).
Skipped when transformers is unavailable.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("transformers", reason="transformers not installed")

from gconbench.metrics.base import MetricResult
from gconbench.metrics.dino_structure import DINOStructureDistance
from gconbench.schema import CanonicalPair


def test_dino_structure_properties() -> None:
    m = DINOStructureDistance(device="cpu")
    assert m.requires == frozenset()
    assert m.supported_devices is None
    assert m.name == "dino_structure_distance"


@pytest.mark.heavy
def test_dino_structure_identity_and_edit(synthetic_pair: CanonicalPair) -> None:
    m = DINOStructureDistance(device="cpu")
    res = m(synthetic_pair)
    assert isinstance(res, MetricResult)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value) and res.value >= 0.0
    assert res.diagnostic["lower_better"] is True

    # identical image on both sides -> structure distance ~0 and self-sim cosine ~1
    identical = synthetic_pair.model_copy(update={"output": synthetic_pair.input})
    res_id = m(identical)
    assert res_id.value < 1e-4
    assert res_id.diagnostic["self_sim_cosine"] > 0.999
    # the appearance-edited pair should be at least as far as the identity pair
    assert res.value >= res_id.value
