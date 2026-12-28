"""Which NeurVPS weights a pair is read with.

The wrapper picks its weights by ``pair.source_id``. Before 2026-11-28 the names of the
known-answer pair sets (``hypersim_warp``, ``hypersim_recomb``, ``holicity_warp``,
``multilum``) were not in the table and fell silently to the outdoor default, so the
Hypersim camera ladder was read with other weights than the edits of the same scenes.
These tests pin the weights for every source id that occurs in a scored manifest and
refuse a name that is in no table. No model is loaded.
"""

from __future__ import annotations

import pytest

from gconbench.metrics.vanishing import NeurVPSVanishingPointConsistency
from gconbench.schema import CanonicalPair

# Every source id found in a manifest with a score of this metric (scout of 2026-11-27),
# and the weights it must be read with.
EXPECTED = {
    "hypersim": "scannet",  # indoor, editor edits
    "hypersim_warp": "scannet",  # indoor, camera ladders (was the default su3)
    "hypersim_recomb": "scannet",  # indoor, content-only pairs (was the default su3)
    "holicity": "su3",  # outdoor, editor edits
    "holicity_warp": "su3",  # outdoor, camera ladder (was the default, same weights)
    "multilum": "scannet",  # indoor rooms
    "aligned_images": "su3",  # fixed webcams; unchanged
    "user_seed_inputs": "su3",  # calibration seeds; unchanged
    "metric_audit": "su3",  # the synthetic invariant battery (Audit A); the default of its earlier runs
}


def _metric() -> NeurVPSVanishingPointConsistency:
    return NeurVPSVanishingPointConsistency(device="cpu")


@pytest.mark.parametrize(("source_id", "variant"), sorted(EXPECTED.items()))
def test_every_scored_source_id_has_its_weights(
    synthetic_pair: CanonicalPair, source_id: str, variant: str
) -> None:
    pair = synthetic_pair.model_copy(update={"source_id": source_id})
    assert _metric()._resolve_variant(pair) == variant


def test_the_same_scenes_get_the_same_weights_on_ladders_and_on_edits(
    synthetic_pair: CanonicalPair,
) -> None:
    m = _metric()
    names = ("hypersim", "hypersim_warp", "hypersim_recomb")
    got = {m._resolve_variant(synthetic_pair.model_copy(update={"source_id": n})) for n in names}
    assert got == {"scannet"}


def test_a_source_id_in_no_table_is_refused(synthetic_pair: CanonicalPair) -> None:
    pair = synthetic_pair.model_copy(update={"source_id": "some_new_dataset"})
    with pytest.raises(ValueError, match="some_new_dataset"):
        _metric()._resolve_variant(pair)


def test_an_explicit_variant_still_wins(synthetic_pair: CanonicalPair) -> None:
    pair = synthetic_pair.model_copy(update={"source_id": "some_new_dataset"})
    m = NeurVPSVanishingPointConsistency(device="cpu", variant="tmm17")
    assert m._resolve_variant(pair) == "tmm17"
