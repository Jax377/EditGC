"""The Scene concept: a fixed-geometry unit grouping its captures and edits.

A **scene** is one underlying geometry (a camera pose / scene layout as projected)
shown together with everything that shares it:

  - **real variants**  - appearance captures of the same geometry (MultiLum
    relightings, AlignedImages times of day): a geometry-consistency metric must
    score these at its noise floor. This is the *orthogonality* bed.
  - **GT captures**     - pairs carrying ground-truth depth / normals / camera
    (HoliCity, Hypersim) for that geometry, which bound the estimator noise floor.
  - **edits**           - ``model_edit`` pairs generated from one of those captures,
    optionally at increasing severity. This is the *sensitivity* bed.

``Scene`` is a derived, in-memory view over ``CanonicalPair`` rows, not a new
schema type and not a manifest format: ``CanonicalPair`` stays the on-disk
contract. The grouping key is ``provenance["scene_key"]``, a
source-namespaced fixed-geometry id set by every adapter (and inherited by
generated edits via the manifest loader). It falls back to the input image path
so legacy flat-seed manifests still group one input's edits together.

This module is the single definition of "scene" imported by the viewer, eval, and
ingest, so they never re-derive the grouping independently.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from gconbench.schema import CanonicalPair, Geometry

# Geometry GT field names, read from the schema so this stays in sync if the
# Geometry block grows (same source-of-truth trick as runner._missing_requirements).
_GT_FIELDS: tuple[str, ...] = tuple(Geometry.model_fields)

# Provenance ``role`` marking an estimator-vs-GT self-comparison (input == output),
# set by the holicity / hypersim adapters. Those pairs use ``pair_kind="modality"``,
# so the role is what distinguishes a GT-validation capture from any other modality
# pair; the viewer keys its GT-validation lens off this.
GT_VALIDATION_ROLE = "gt_validation"

# The display types a scene can take, driving the viewer's default lens.
SCENE_TYPES = ("gt_validation", "variant", "edit", "mixed")


def classify_scene_type(*, n_gt_validation: int, n_real_variants: int, n_edits: int) -> str:
    """Derive a scene's display type from its member-role counts.

    The viewer picks a default lens from this. Precedence puts the browse-oriented
    ``edit`` scene first (a scene carrying generated edits is a sensitivity bed even
    when a GT capture shares its ``scene_key``), then appearance-variant positive
    controls (``variant``), then pure estimator-vs-GT self-comparisons
    (``gt_validation``); anything else is ``mixed``. The single definition of scene
    type, shared by the viewer manifest and any eval/ingest consumer.
    """
    if n_edits > 0:
        return "edit"
    if n_real_variants > 0:
        return "variant"
    if n_gt_validation > 0:
        return "gt_validation"
    return "mixed"


def scene_key_of(pair: CanonicalPair) -> str:
    """The fixed-geometry grouping key for a pair.

    Adapters set ``provenance["scene_key"]`` to a source-namespaced fixed-geometry
    unit (e.g. ``"holicity/<crop_id>"``, ``"hypersim/<scene>/<cam>/frame.NNNN"``,
    ``"multilum/<split>/<scene>"``). Generated edits inherit their source capture's
    scene_key. Falls back to the input image path so a legacy manifest (flat seeds,
    no scene_key) still groups one input's edits into one scene.
    """
    return pair.provenance.get("scene_key") or pair.input.path


def pair_has_gt(pair: CanonicalPair) -> bool:
    """Whether a pair carries any geometry ground truth (depth/normals/camera/...)."""
    g = pair.geometry
    return g is not None and any(getattr(g, f) is not None for f in _GT_FIELDS)


@dataclass(frozen=True)
class Scene:
    """A fixed-geometry unit and the pairs that share it (a derived view)."""

    scene_key: str
    source_id: str
    members: tuple[CanonicalPair, ...]

    @property
    def gt_captures(self) -> list[CanonicalPair]:
        """Member pairs carrying any geometry ground truth."""
        return [p for p in self.members if pair_has_gt(p)]

    @property
    def real_variants(self) -> list[CanonicalPair]:
        """Geometry-preserving appearance captures (positive controls)."""
        return [
            p
            for p in self.members
            if p.pair_kind == "real_real" or p.provenance.get("role") == "positive_control"
        ]

    @property
    def edits(self) -> list[CanonicalPair]:
        """Model-generated edits of this scene."""
        return [p for p in self.members if p.pair_kind == "model_edit"]

    @property
    def gt_validation_captures(self) -> list[CanonicalPair]:
        """Members that are estimator-vs-GT self-comparisons (input == output)."""
        return [p for p in self.members if p.provenance.get("role") == GT_VALIDATION_ROLE]

    @property
    def has_gt(self) -> bool:
        return any(pair_has_gt(p) for p in self.members)

    @property
    def scene_type(self) -> str:
        """Display type driving the viewer's default lens (see :func:`classify_scene_type`)."""
        return classify_scene_type(
            n_gt_validation=len(self.gt_validation_captures),
            n_real_variants=len(self.real_variants),
            n_edits=len(self.edits),
        )

    def summary(self) -> dict[str, object]:
        return {
            "scene_key": self.scene_key,
            "source_id": self.source_id,
            "n_members": len(self.members),
            "n_real_variants": len(self.real_variants),
            "n_gt_validation": len(self.gt_validation_captures),
            "n_edits": len(self.edits),
            "has_gt": self.has_gt,
            "scene_type": self.scene_type,
        }


def group_into_scenes(pairs: Iterable[CanonicalPair]) -> list[Scene]:
    """Group pairs into ``Scene`` objects by their ``scene_key``.

    Order-stable: scenes are returned sorted by ``scene_key`` and members keep
    their input order. This is the single grouping the viewer, eval, and ingest
    all use, so "what is a scene" is defined in exactly one place.
    """
    buckets: dict[str, list[CanonicalPair]] = {}
    source_of: dict[str, str] = {}
    for pair in pairs:
        key = scene_key_of(pair)
        buckets.setdefault(key, []).append(pair)
        source_of.setdefault(key, pair.source_id)
    return [
        Scene(scene_key=key, source_id=source_of[key], members=tuple(members))
        for key, members in sorted(buckets.items())
    ]


__all__ = [
    "GT_VALIDATION_ROLE",
    "SCENE_TYPES",
    "Scene",
    "classify_scene_type",
    "group_into_scenes",
    "pair_has_gt",
    "scene_key_of",
]
