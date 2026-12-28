"""Content-mix sources: a training source whose "B under other lighting" is B under other content.

Use recoloured and retextured pairs for training only, on training scenes.
The wrapped source keeps its scenes, items, splits, exclusions, donors and geometry. Only
``Base.relight`` changes. It returns B after a chain of one to three content-only changes:
the wrapped source's own relight (always first, because a source relights B itself), and
``recolor`` and ``retexture`` of gconbench.scorer.constructed in a drawn order. None of
them moves an outline, so every target stays what the recipe says:

* the ``relight`` recipe on such a source is a content-only pair (all-zero target) of a
  drawn chain, and
* a violation or whole-picture recipe with ``relit=True`` starts from the changed B.

A chain of two or three stands for a content change on top of an image whose appearance
was already changed, which is what a content-only change of an editor's output is.

The chain is the first draw of the generator, so ``chain_of_seed(relight_seed, ...)``
tells which chain an example's ``relight_seed`` (in its meta) gave.

The dataset name is the wrapped one, so the exclusion list applies unchanged. An example
key therefore does not tell a content-mix example from a plain one: these sources are
built only with the plan ``train_content`` and a plan seed of their own
(scripts/scorer_build_cache.py refuses anything else).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from gconbench.scorer.builder.core import Base
from gconbench.scorer.builder.registry import get_source, register_source

KINDS = ("relight", "recolor", "retexture")
CHAIN_P = (0.4, 0.4, 0.2)  # one, two or three changes
CONTENT_SOURCES = {
    "hypersim_content": "hypersim",
    "multilum_content": "multilum",
    "holicity_content": "holicity",
}


def _draw_chain(rng: np.random.Generator, can_relight: bool) -> tuple[str, ...]:
    kinds = KINDS if can_relight else KINDS[1:]
    n = min(1 + int(rng.choice(len(CHAIN_P), p=CHAIN_P)), len(kinds))
    chain = [kinds[int(i)] for i in rng.permutation(len(kinds))[:n]]
    chain.sort(key=lambda k: k != "relight")  # stable: the relight first, the rest as drawn
    return tuple(chain)


def chain_of_seed(seed: int, can_relight: bool) -> tuple[str, ...]:
    """The chain that ``Base.relit_image(seed)`` of a content-mix source applies."""
    return _draw_chain(np.random.default_rng(seed), can_relight)


def content_image(
    base: Base,
    relight: Callable[[np.random.Generator], np.ndarray] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """``base.image_b`` after the chain drawn from ``rng``."""
    from gconbench.scorer import constructed

    img = base.image_b
    for kind in _draw_chain(rng, relight is not None):
        if kind == "relight":
            img = relight(rng)
        else:
            fn = constructed.recolor if kind == "recolor" else constructed.retexture
            img = fn(replace(base, image_b=img), rng).image_b
    return img


class ContentMix:
    """A registered source with the content chain as its relight."""

    inner_name: str

    def __init__(self, split: str = "train", **kwargs) -> None:
        self.inner = get_source(self.inner_name)(split=split, **kwargs)
        self.dataset = self.inner.dataset
        self.split = split
        self.removed = self.inner.removed
        self.scenes = getattr(self.inner, "scenes", None)

    def items(self) -> list[str]:
        return self.inner.items()

    def scene_of(self, item: str) -> str:
        return self.inner.scene_of(item)

    def load(self, item: str) -> Base:
        base = self.inner.load(item)
        own = base.relight

        def relight(rng: np.random.Generator) -> np.ndarray:
            return content_image(base, own, rng)

        return replace(base, relight=relight)


@register_source("hypersim_content")
class HypersimContent(ContentMix):
    inner_name = "hypersim"


@register_source("multilum_content")
class MultilumContent(ContentMix):
    inner_name = "multilum"


@register_source("holicity_content")
class HoliCityContent(ContentMix):
    inner_name = "holicity"
