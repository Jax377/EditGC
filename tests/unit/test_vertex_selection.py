"""Cross-check the non-image replication record against the run configurations."""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from gconbench.utils.paths import relative_path_problem

ROOT = Path(__file__).resolve().parents[2] / "configs/generation"


def test_vertex_selection_matches_runs():
    controls = {
        "hypersim_nbpro": ("CC-BY-SA-3.0", 154),
        "holicity_nbpro": ("Non-commercial research", 150),
        "multilum_cloud": ("CC-BY", 8),
        "holicity_fresh_nbpro": ("Non-commercial research", 200),
        "holicity_fresh_nb21": ("Non-commercial research", 200),
    }
    prompts = {
        p["name"]
        for file in (ROOT / "prompts").glob("*.yaml")
        for p in yaml.safe_load(file.read_text(encoding="utf-8"))["presets"]
        if p["enabled"]
    }
    with (ROOT / "vertex_selection.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "run_id",
            "input_path",
            "license",
            "input_sha256",
            "provider",
            "model",
            "presets",
        ]
        rows = list(reader)
    all_calls = Counter()
    for config, (label, count) in controls.items():
        run = yaml.safe_load((ROOT / "runs" / f"{config}.yaml").read_text(encoding="utf-8"))
        (provider,) = [p for p in run["providers"] if p["id"].startswith("vertex_")]
        allowed = set(run.get("preset_filter", {}).get("names", prompts))
        assert allowed <= prompts
        actual = defaultdict(set)
        for row in rows:
            if row["run_id"] != run["run_id"] or row["provider"] != provider["id"]:
                continue
            assert row["license"] == label
            assert relative_path_problem(row["input_path"]) is None
            assert re.fullmatch("[a-f0-9]{64}", row["input_sha256"])
            key = row["input_path"], row["input_sha256"]
            for preset in row["presets"].split():
                assert preset not in actual[key]
                actual[key].add(preset)
                all_calls[row["model"]] += 1
        assert len(actual) == count
        assert all(cell == allowed for cell in actual.values())

    assert sum(all_calls.values()) == sum(len(r["presets"].split()) for r in rows)
    assert all_calls == {
        "gemini-3-pro-image-preview": 1629,
        "gemini-3-pro-image": 2915,
        "gemini-nano-banana-2.1": 800,
    }
