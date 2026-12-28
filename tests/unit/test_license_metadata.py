"""Check the license descriptions shown by the offline metric registry."""

import pytest

from gconbench.metrics import load_all, registry


@pytest.mark.parametrize(
    ("name", "terms"),
    [
        ("perspective_field_apfd", ("Adobe Research", "noncommercial", "no redistribution")),
        ("pyiqa_ssim", ("NTU S-Lab", "CC BY-NC-SA 4.0")),
        ("pyiqa_lpips", ("NTU S-Lab", "CC BY-NC-SA 4.0")),
        ("geocalib_camera_drift", ("Apache-2.0", "CC BY 4.0")),
        ("met3r_consistency", ("MIT", "MASt3R", "CC BY-NC-SA 4.0")),
        ("geowarp_consistency", ("DINOv3", "non-commercial research")),
        ("geometry_scorer", ("DINOv3", "non-commercial research")),
        ("clip_image_similarity", ("OpenCLIP", "timm", "Apache-2.0")),
        ("pidinet_edge_consistency", ("research", "commercial")),
        ("metric3d_normal_consistency", ("BSD-2-Clause", "commercial")),
        ("dreamsim", ("MIT", "ensemble")),
    ],
)
def test_components_are_identified_separately(name, terms):
    load_all()
    label = registry.get(name).backbone_license
    for term in terms:
        assert term in label
