"""Content-only recipes: B changes what surfaces look like, never where outlines are.

Their local target is all zero: the truth of the base is passed through
unchanged.
"""

from __future__ import annotations

import numpy as np

from gconbench.scorer.builder.core import Base, RecipeResult
from gconbench.scorer.builder.registry import register_recipe


@register_recipe("relight", violation=None)
def relight(base: Base, rng: np.random.Generator, relight_seed: int | None = None) -> RecipeResult:
    """B under other lighting. ``relight_seed`` pins the lighting so a violation recipe
    with ``relit=True`` and the same seed shares this exact B outside its region."""
    seed = int(rng.integers(2**31)) if relight_seed is None else int(relight_seed)
    return RecipeResult(
        image_b=base.relit_image(seed), truth=base.truth, meta={"relight_seed": seed}
    )


@register_recipe("identity", violation=None)
def identity(base: Base, rng: np.random.Generator) -> RecipeResult:
    """B as the source gives it (A itself for a single frame)."""
    return RecipeResult(image_b=base.image_b.copy(), truth=base.truth)
