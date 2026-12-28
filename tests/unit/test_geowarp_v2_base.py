"""The RoMa v2 base for arm B is the authors' 2.0.1 release.

2.0.0's refiner fed the already-warped B features into the local correlation (applying
the warp twice); 2.0.1 fixes the input and ships retrained refiners in a new weight file
(romav2.0.1.pt; DINOv3 and matcher bit-identical to romav2.pt). These tests pin the lib
to that release and, where romav2 is importable (the romav2 venv, WSL ~/roma_env),
check that the installed package is 2.0.1 with the fixed correlation input.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))
import geowarp_v2_lib as lib

SHA_201 = "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7"


def test_lib_pins_the_201_release() -> None:
    assert lib.ROMAV2_VERSION == "2.0.1"
    assert lib.BASE_TAG == "romav2_2.0.1"
    assert lib.ROMAV2_WEIGHTS_FILE == "romav2.0.1.pt"
    assert lib.ROMAV2_SHA256 == SHA_201


def test_resolved_base_weights_is_the_201_file(monkeypatch, tmp_path) -> None:
    import torch

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    assert lib.resolved_base_weights() == tmp_path / "checkpoints" / "romav2.0.1.pt"


def test_verify_base_weights_names_the_201_file_when_missing(monkeypatch, tmp_path) -> None:
    import torch

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    with pytest.raises(SystemExit, match=r"romav2\.0\.1\.pt"):
        lib.verify_base_weights()


def test_checkpoint_from_the_200_base_is_refused() -> None:
    """A 2.0.0-era checkpoint (the five B pilots) must not load into a 2.0.1 model."""

    class _Model:
        def load_state_dict(self, *a, **k):  # pragma: no cover - must not be reached
            raise AssertionError("load_state_dict reached for a foreign base")

    ck = {"base": "romav2_2.0.0", "base_sha256": "3516ccdbbd8e", "model": {}}
    with pytest.raises(RuntimeError, match=r"romav2_2.0.0"):
        lib.load_v2_weights(_Model(), ck)


@pytest.mark.skipif(importlib.util.find_spec("romav2") is None, reason="romav2 not installed here")
def test_installed_romav2_is_201_with_the_unwarped_correlation_input() -> None:
    import importlib.metadata

    import romav2.refiner as rf

    assert importlib.metadata.version("romav2") == "2.0.1"
    src = inspect.getsource(rf.ConvRefiner.forward)
    call = src[src.index("local_correlation(") :]
    call = call[: call.index(")\n")]
    assert "f_B.permute(0, 3, 1, 2)" in call, "local_correlation must get the UNWARPED f_B (2.0.1)"
    assert "f_B_bdhw" not in call
