"""Estimate local changes and whole-picture motion from frozen correspondences.

For each direction the scorer receives displacement and certainty on a
560 x 560 grid. The head predicts local violations per cell. The readout
reports the affected area as a percentage of the frame and estimates
whole-picture motion from the best-fit homography of the confident
input-to-output matches.

Modules:

* :mod:`gconbench.scorer.grid`        the 560 grid, normalized coordinates, ref-px
* :mod:`gconbench.scorer.homography`  the robust best-fit homography (targets and readout)
* :mod:`gconbench.scorer.maps`        matcher output -> per-direction maps, head input
* :mod:`gconbench.scorer.readout`     local area, whole-picture move, median readout
* :mod:`gconbench.scorer.head`        the scorer network and its checkpoint format
* :mod:`gconbench.scorer.builder`     training examples: sources x recipes -> targets
* :mod:`gconbench.scorer.cache`       on-disk map + target cache the trainer reads
* :mod:`gconbench.scorer.train`       the head trainer

The registered metric lives in :mod:`gconbench.metrics.geometry_scorer`.
"""
