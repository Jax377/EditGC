"""A resumed evaluation accepts appended manifest rows and rejects changes to earlier ones."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import geowarp_manifest_record as mr  # noqa: E402


def rows(n: int, start: int = 0) -> list[str]:
    return [
        json.dumps({"pair_id": f"p{i:03d}", "output": {"sha256": f"{i:064x}"}})
        for i in range(start, start + n)
    ]


def manifest(path: Path, lines: list[str], end: str = "\n") -> Path:
    path.write_bytes(("\n".join(lines) + end).encode("utf-8"))
    return path


def sidecar(path: Path, bom: bool = True) -> Path:
    """Handle the optional UTF-8 BOM from PowerShell 5.1."""
    body = json.dumps({"metric": "geowarp_consistency", "checkpoint": "c.pt", "weights_sha256": "a" * 64,
                       "tag": "s3", "matcher": "m"})  # fmt: skip
    path.write_text(body, encoding="utf-8-sig" if bom else "utf-8")
    return path


def test_the_first_record_holds_the_whole_manifest(tmp_path):
    man = manifest(tmp_path / "manifest.jsonl", rows(5))
    side = sidecar(tmp_path / "e.csv.ckpt.json")
    rec = mr.record(side, man, now="2026-11-17 10:00:00")
    assert (rec["rows"], rec["written"]) == (5, "2026-11-17 10:00:00")
    assert rec["sha256"] == mr.rows_digest(man)[1] and len(rec["sha256"]) == 64
    d = json.loads(side.read_text(encoding="utf-8-sig"))
    assert d[mr.KEY] == [rec]
    # the fields the rescore script compares on a resume are untouched
    assert (d["checkpoint"], d["weights_sha256"], d["tag"], d["metric"]) == (
        "c.pt",
        "a" * 64,
        "s3",
        "geowarp_consistency",
    )
    mr.require_current(side, man)  # a reader accepts it


def test_appended_rows_allow_a_resume_and_a_reader_wants_the_new_record(tmp_path):
    man = manifest(tmp_path / "manifest.jsonl", rows(5))
    side = sidecar(tmp_path / "e.csv.ckpt.json")
    mr.record(side, man)
    manifest(man, rows(8))  # three rows appended, the first five unchanged
    # before the resume the last record is not the manifest as it stands
    with pytest.raises(mr.ManifestRecordError, match="5 rows"):
        mr.require_current(side, man)
    mr.check_resume(side, man)  # allowed: the recorded rows are still the first rows
    rec = mr.record(side, man)
    assert rec["rows"] == 8
    assert [r["rows"] for r in json.loads(side.read_text(encoding="utf-8-sig"))[mr.KEY]] == [5, 8]
    mr.require_current(side, man)


@pytest.mark.parametrize(
    "change",
    [
        lambda ls: [*ls[:2], ls[2].replace("p002", "p002x"), *ls[3:]],  # another pair id
        lambda ls: [
            *ls[:2],
            ls[2].replace(f"{2:064x}", f"{99:064x}"),
            *ls[3:],
        ],  # the image replaced
        lambda ls: [ls[1], ls[0], *ls[2:]],  # two rows swapped
        lambda ls: ls[:4],  # a row removed
        lambda ls: [*ls[:4], *rows(3, 10)],  # the last row replaced, rows appended
    ],
)
def test_a_changed_row_refuses_the_resume(tmp_path, change):
    """The case of the 80 regenerated edits: the row keeps its pair id, the image changes."""
    man = manifest(tmp_path / "manifest.jsonl", rows(5))
    side = sidecar(tmp_path / "e.csv.ckpt.json")
    mr.record(side, man)
    manifest(man, change(rows(5)))
    with pytest.raises(mr.ManifestRecordError, match="score the run again"):
        mr.check_resume(side, man)
    with pytest.raises(mr.ManifestRecordError):
        mr.record(side, man)  # recording is a resume: refused, and nothing is added
    assert len(json.loads(side.read_text(encoding="utf-8-sig"))[mr.KEY]) == 1
    with pytest.raises(mr.ManifestRecordError):
        mr.require_current(side, man)


def test_line_ends_and_blank_lines_are_not_a_change(tmp_path):
    man = manifest(tmp_path / "manifest.jsonl", rows(4), end="")  # no line end after the last row
    side = sidecar(tmp_path / "e.csv.ckpt.json")
    mr.record(side, man)
    man.write_bytes(("\r\n".join(rows(4)) + "\r\n\r\n").encode("utf-8"))  # CRLF and a blank line
    mr.require_current(side, man)
    mr.check_resume(side, man)
    # appending to a file whose last row had no line end is an append
    manifest(man, rows(6))
    mr.check_resume(side, man)


def test_a_sidecar_without_a_record(tmp_path):
    man = manifest(tmp_path / "manifest.jsonl", rows(3))
    side = sidecar(tmp_path / "e.csv.ckpt.json")
    # a file that was started before the record existed cannot be resumed or read
    with pytest.raises(mr.ManifestRecordError, match="no record"):
        mr.check_resume(side, man)
    with pytest.raises(mr.ManifestRecordError, match="no record"):
        mr.require_current(side, man)
    with pytest.raises(mr.ManifestRecordError, match="not found"):
        mr.require_current(tmp_path / "nowhere.ckpt.json", man)


def test_the_command_line(tmp_path, capsys):
    man = manifest(tmp_path / "manifest.jsonl", rows(5))
    side = sidecar(tmp_path / "e.csv.ckpt.json")
    # a fresh file: the sidecar was just written by the rescore script, no eval csv yet
    assert mr.main(["--sidecar", str(side), "--manifest", str(man), "--start"]) == 0
    assert "recorded 5 rows" in capsys.readouterr().out
    # a resume of the same manifest
    assert mr.main(["--sidecar", str(side), "--manifest", str(man), "--resume"]) == 0
    # a changed row
    manifest(man, [*rows(4), rows(1, 50)[0]])
    assert mr.main(["--sidecar", str(side), "--manifest", str(man), "--check"]) == 1
    assert mr.main(["--sidecar", str(side), "--manifest", str(man), "--resume"]) == 1
    err = capsys.readouterr().err
    assert "REFUSED" in err and "score the run again" in err
    # --start on a sidecar that already has a record is a mistake of the caller
    assert mr.main(["--sidecar", str(side), "--manifest", str(man), "--start"]) == 1


def test_a_record_for_a_fresh_score_file_without_a_checkpoint_sidecar(tmp_path, capsys):
    """A panel file (LPIPS) has no checkpoint sidecar. Scored fresh for a whole run, it gets
    its record beside it, started BEFORE the scoring line: the file must not exist yet."""
    man = manifest(tmp_path / "manifest.jsonl", rows(5))
    score = tmp_path / "_eval" / "eval_lpips_fresh.csv"
    rec = mr.record_path_for(score)
    assert rec.name == "eval_lpips_fresh.csv.manifest.json"
    args = ["--sidecar", str(rec), "--manifest", str(man), "--start", "--new-for", str(score)]
    assert mr.main(args) == 0
    d = json.loads(rec.read_text(encoding="utf-8"))
    assert d["file"] == "eval_lpips_fresh.csv" and [r["rows"] for r in d[mr.KEY]] == [5]
    mr.require_current(rec, man)
    # a second start is refused, and so is a start for a file that already holds scores
    assert mr.main(args) == 1
    other = tmp_path / "_eval" / "eval_old.csv"
    other.write_text("pair_id,metric,value\n", encoding="utf-8")
    assert mr.main(["--sidecar", str(mr.record_path_for(other)), "--manifest", str(man), "--start",
                    "--new-for", str(other)]) == 1  # fmt: skip
    assert "fresh file" in capsys.readouterr().err
    assert not mr.record_path_for(other).exists()
    # --new-for belongs to --start
    assert (
        mr.main(
            ["--sidecar", str(rec), "--manifest", str(man), "--resume", "--new-for", str(score)]
        )
        == 1
    )
