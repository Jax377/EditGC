"""Recipes: one module per family, each registering with ``register_recipe``.

A recipe is ``fn(base, rng, **params) -> RecipeResult``: it builds image B from a
base and updates the truth. Parameters left out are drawn from ``rng``; evaluation
sets pin them. Recipes never compute targets (``builder/targets.py`` does).
"""
