"""Path-resolution hardening (audit D1/D3).

``resolve_in_data`` previously checked only ``Path.is_absolute()``, which on
Windows lets rooted drive-less paths ('/etc/passwd') replace the data-root
component and escape the root, for reads AND for the generation pipeline's
writes.
"""

from __future__ import annotations

import pytest

from gconbench.utils.paths import relative_path_problem, resolve_in_data


def test_resolve_in_data_resolves_under_root(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    out = resolve_in_data("raw/x.png")
    assert str(out).startswith(str(tmp_path))


@pytest.mark.parametrize(
    "bad",
    [
        "/etc/passwd",  # rooted drive-less: escapes on Windows
        "\\foo\\bar",  # rooted, backslash flavor
        "C:/x/y.png",  # Windows absolute
        "C:x.png",  # drive-relative
        "//server/share/x",  # UNC
        "../x.png",  # parent escape
        "a/../../x.png",  # nested parent escape
        "a\\b\\c.png",  # backslash separators (single component on Mac)
        "",  # empty
    ],
)
def test_resolve_in_data_rejects_unsafe(tmp_path, monkeypatch, bad: str) -> None:
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    assert relative_path_problem(bad) is not None
    with pytest.raises(ValueError):
        resolve_in_data(bad)


def test_relative_path_problem_accepts_normal_paths() -> None:
    for ok in ("raw/x.png", "generated/p/r/ps/a-1a2b3c4d__s00.png", "x.png"):
        assert relative_path_problem(ok) is None
