"""Training examples for the learned scorer: sources x recipes -> per-direction targets.

Sources provide pairs with known geometry. Recipes construct image B and
update the correspondences. ``targets.py`` turns them into targets and
ignore masks for both directions on the 560 grid. :func:`build_example`
rejects base and donor scenes on the shared exclusion list (``split.py``).
"""

from gconbench.scorer.builder.build import MEASURED_BANDS, build_example, example_key, file_stem
from gconbench.scorer.builder.core import (
    Base,
    Example,
    ExcludedSceneError,
    RecipeResult,
    Source,
    Truth,
)
from gconbench.scorer.builder.registry import (
    VIOLATIONS,
    RecipeSpec,
    get_recipe,
    get_source,
    recipe_names,
    register_recipe,
    register_source,
    source_names,
)
from gconbench.scorer.builder.split import check_scene_allowed, excluded_scenes
from gconbench.scorer.builder.targets import CUT_REFPX, DirectionTarget, direction_target

__all__ = [
    "CUT_REFPX",
    "MEASURED_BANDS",
    "VIOLATIONS",
    "Base",
    "DirectionTarget",
    "Example",
    "ExcludedSceneError",
    "RecipeResult",
    "RecipeSpec",
    "Source",
    "Truth",
    "build_example",
    "check_scene_allowed",
    "direction_target",
    "example_key",
    "excluded_scenes",
    "file_stem",
    "get_recipe",
    "get_source",
    "recipe_names",
    "register_recipe",
    "register_source",
    "source_names",
]
