"""Show what the geometry readout reports for two known displacements.

The maps and local predictions are specified by hand. This exercises the
readout without estimating correspondences or running a trained network.
"""

import numpy as np

from gconbench.scorer.grid import REFPX
from gconbench.scorer.readout import ScorerReadout, readout


def example(local: bool, size: int = 64) -> ScorerReadout:
    """Move a central square or the whole frame by two reference pixels."""
    field = np.zeros((size, size, 2), dtype=np.float32)
    predicted = np.zeros((size, size), dtype=np.float32)
    if local:
        center = slice(3 * size // 8, 5 * size // 8)
        field[center, center, 0] = 2.0 / REFPX
        predicted[center, center] = 1.0
    else:
        field[:, :, 0] = 2.0 / REFPX
    # The AB readout uses the forward field and both coverage maps.
    certainty = np.ones_like(predicted)
    maps = {"disp_ab": field, "cert_ab": certainty, "cert_ba": certainty}
    return readout(maps, predicted, None, arm="AB")


if __name__ == "__main__":
    print("Synthetic maps         median (ref-px)    local (%)    whole picture (ref-px)")
    for name, local in [("Central square", True), ("Whole frame", False)]:
        result = example(local)
        print(
            f"{name:<22} {result.median_refpx:14.2f} {result.local_area_pct:12.2f}"
            f" {abs(result.whole_picture_move_refpx):24.2f}"
        )
