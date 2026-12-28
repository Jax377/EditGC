"""Convert the three typeset editor tables to tidy CSV at their printed precision."""

import csv
import re
import sys
from pathlib import Path

TABLES = Path(__file__).resolve().parents[1] / "tables"


def rows():
    for dataset in ("hypersim", "holicity", "multilum"):
        table = TABLES / f"results_editors_{dataset}.tex"
        group = None
        for line in table.read_text(encoding="utf-8").splitlines():
            if line.startswith(r"\multicolumn"):
                match = re.search("Geometry-(preserving|changing) prompts", line)
                group = match[1] if match else None
            if group is None or " & " not in line:
                continue
            editor, *values, missing, lpips = line.removesuffix(r" \\").split(" & ")
            result = [dataset, group, editor]
            if len(values) != 3:
                raise ValueError(f"{table.name}: unexpected row {line}")
            for cell in values:
                match = re.fullmatch(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", cell)
                if not match:
                    raise ValueError(f"{table.name}: unexpected interval {cell}")
                result.extend(match.groups())
            yield [*result, missing, lpips]


def export(stream):
    writer = csv.writer(stream, lineterminator="\n")
    header = ["dataset", "prompt_group", "editor"]
    for field in ("changed_pct", "local_pct", "median_displacement_refpx"):
        header.extend([field, field + "_low", field + "_high"])
    writer.writerow([*header, "undefined_count", "median_lpips"])
    writer.writerows(rows())


if __name__ == "__main__":
    export(sys.stdout)
