"""Label suggestions from synthetic two-direction maps with a known answer."""

from __future__ import annotations

import numpy as np

from gconbench.viewer.label_suggest import suggest

N = 560


def _identity_maps() -> dict[str, np.ndarray]:
    z = np.zeros((N, N, 2), np.float32)
    one = np.ones((N, N), np.float32)
    return {"disp_ab": z.copy(), "cert_ab": one.copy(), "disp_ba": z.copy(), "cert_ba": one.copy()}


def _self(n: int = N) -> np.ndarray:
    return np.ones((n, n), np.float32)


def test_identity_suggests_nothing() -> None:
    s = suggest(_identity_maps(), _self(), _self())
    assert s == {"whole": "unchanged", "boxes": []}


def test_ba_hole_is_added_ab_hole_is_removed() -> None:
    m = _identity_maps()
    m["cert_ba"][100:160, 200:280] = 0.0  # B content without origin
    m["cert_ab"][400:450, 50:120] = 0.0  # A content without counterpart
    s = suggest(m, _self(), _self())
    types = sorted(b["type"] for b in s["boxes"])
    assert types == ["added", "removed"]
    added = next(b for b in s["boxes"] if b["type"] == "added")
    assert abs(added["x0"] - 200 / N) < 0.01 and abs(added["y1"] - 160 / N) < 0.01


def test_hole_that_is_also_a_self_hole_is_ignored() -> None:
    # Sky: no certainty even when A is matched with itself.
    m = _identity_maps()
    m["cert_ab"][:120, :] = 0.0
    m["cert_ba"][:120, :] = 0.0
    sky = _self()
    sky[:120, :] = 0.0
    assert suggest(m, sky, sky)["boxes"] == []


def test_local_displacement_is_moved_whole_shift_is_whole() -> None:
    m = _identity_maps()
    m["disp_ab"][300:380, 300:380, 0] = 20 * 2 / N  # a patch moved 20 grid px
    s = suggest(m, _self(), _self())
    assert s["whole"] == "unchanged"
    assert [b["type"] for b in s["boxes"]] == ["moved"]

    g = _identity_maps()
    g["disp_ab"][..., 0] = 0.1  # whole frame shifted by 0.1 normalized = 25.6 ref-px
    g["disp_ba"][..., 0] = -0.1
    s = suggest(g, _self(), _self())
    assert s["whole"] == "moved"
    assert s["boxes"] == []


def test_tiny_holes_are_not_suggested() -> None:
    m = _identity_maps()
    m["cert_ba"][10:14, 10:14] = 0.0
    assert suggest(m, _self(), _self())["boxes"] == []


def test_frame_sized_regions_are_not_local() -> None:
    m = _identity_maps()
    m["cert_ba"][50:450, 50:450] = 0.0  # half the frame: fog or redraw, not a local change
    assert suggest(m, _self(), _self())["boxes"] == []
