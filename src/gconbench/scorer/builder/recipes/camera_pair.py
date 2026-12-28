"""The camera recipe: B is the other view of a real camera pair, as the source gives it.

A real camera move is not one of the constructed violation types: its whole-picture
part goes to the whole-picture number, and what is left (parallax, occluded and
disoccluded content) is in the target through the source's depth-tested truth
(builder/camera.py). The recipe changes
nothing; it exists so that camera pairs are their own recipe in the cache and in the
trainer's homogeneous batches, apart from ``identity`` (a preserved twin on every
source whose B is A or a tripod relight).
"""

from __future__ import annotations

import numpy as np

from gconbench.scorer.builder.core import Base, RecipeResult
from gconbench.scorer.builder.registry import register_recipe


@register_recipe("camera", violation=None)
def camera(base: Base, rng: np.random.Generator) -> RecipeResult:
    """B as the source gives it, with the source's own meta and QC arrays."""
    return RecipeResult(
        image_b=base.image_b.copy(),
        truth=base.truth,
        meta=dict(base.meta),
        arrays=dict(base.arrays),
    )
