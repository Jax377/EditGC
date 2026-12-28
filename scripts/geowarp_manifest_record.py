"""Check which manifest rows an evaluation file was scored on.

The eval runner resumes a file by skipping the cells it already holds. If a row
of the manifest changes under an unchanged pair id (an edit generated again, an alignment
written into the row), a resumed file keeps the old value of that pair, and the file is then
newer than the manifest, so a date check does not see it.

The record. The sidecar ``<eval file>.ckpt.json`` gets a list ``manifest_records``. At the
start of a rescore and at every resume one entry is added: the time, the number of rows of
the manifest and the sha256 of exactly those rows. Before a resume the last entry is
checked: its rows must still be the first rows of the manifest, row by row. Appended rows
are fine (the resume scores them), a changed, removed or reordered row refuses the resume:
the run is then scored again into a fresh file. A reader (the editor tables) requires that
the last entry is the whole manifest as it stands, so a file that was not resumed through
the rescore script after an append is refused as well.

A row is a non-empty line of the manifest without its line end, so a missing final line end,
CRLF or a blank line is no change.

    python scripts/geowarp_manifest_record.py --sidecar <file>.ckpt.json --manifest <manifest> --start
    ... --resume      check the last entry against the manifest, then add an entry
    ... --check       check only (no write)

A score file without a checkpoint sidecar (a panel metric such as pyiqa_lpips, scored fresh
for a whole run after its manifest is final) gets its record in ``<file>.manifest.json``.
It is started BEFORE the scoring line, while the score file does not exist yet:

    python scripts/geowarp_manifest_record.py --sidecar <file>.manifest.json \
        --manifest <manifest> --start --new-for <file>
    <the scoring line, into <file>>
A later resume of that scoring line: --resume first. The reader checks the record.
Exit 0, or 1 with a line that starts with REFUSED. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

KEY = "manifest_records"


class ManifestRecordError(ValueError):
    """The manifest is not the one the eval file was scored on, or nothing says which it was."""


def record_path_for(score_file: str | Path) -> Path:
    """Where the record of a score file without a checkpoint sidecar lives."""
    return Path(str(score_file) + ".manifest.json")


def _rows(manifest: str | Path) -> list[bytes]:
    return [ln.rstrip(b"\r\n") for ln in Path(manifest).read_bytes().splitlines() if ln.strip()]


def rows_digest(manifest: str | Path, rows: int | None = None) -> tuple[int, str]:
    """(n, sha256 of the first n rows of the manifest). ``rows`` None: all rows. If the
    manifest has fewer rows than asked for, the digest is the empty string."""
    lines = _rows(manifest)
    n = len(lines) if rows is None else rows
    if n > len(lines):
        return len(lines), ""
    return n, hashlib.sha256(b"\n".join(lines[:n])).hexdigest()


def _read(sidecar: str | Path) -> dict:
    p = Path(sidecar)
    if not p.is_file():
        raise ManifestRecordError(f"{p}: sidecar not found")
    return json.loads(p.read_text(encoding="utf-8-sig"))  # PowerShell 5.1 writes a BOM


def _last(sidecar: str | Path) -> dict:
    recs = _read(sidecar).get(KEY) or []
    if not recs:
        raise ManifestRecordError(
            f"{sidecar}: the sidecar holds no record of the manifest its file was scored on. "
            "Please score the run again into a fresh file"
        )
    return recs[-1]


def check_resume(sidecar: str | Path, manifest: str | Path) -> dict:
    """The last entry's rows are still the first rows of the manifest, or raise."""
    last = _last(sidecar)
    have, sha = rows_digest(manifest, int(last["rows"]))
    if sha != last["sha256"]:
        raise ManifestRecordError(
            f"{manifest}: the {last['rows']} rows that {Path(sidecar).name} was scored on "
            f"(recorded {last.get('written', '?')}) are no longer the first rows of the manifest "
            f"(it has {have if not sha else len(_rows(manifest))} rows now, and at least one of the "
            "recorded rows changed, moved or is gone). A resume would keep the old values of the "
            "changed pairs: score the run again into a fresh file"
        )
    return last


def record(sidecar: str | Path, manifest: str | Path, now: str | None = None) -> dict:
    """Add an entry for the manifest as it stands. With earlier entries this is a resume and
    the last of them is checked first."""
    d = _read(sidecar)
    if d.get(KEY):
        check_resume(sidecar, manifest)
    n, sha = rows_digest(manifest)
    entry = {
        "written": now or dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rows": n,
        "sha256": sha,
    }
    d[KEY] = [*(d.get(KEY) or []), entry]
    Path(sidecar).write_text(json.dumps(d), encoding="utf-8")
    return entry


def start_new(record_file: str | Path, manifest: str | Path, for_file: str | Path) -> dict:
    """The first entry of a record for a score file that has no checkpoint sidecar. The
    score file must not exist yet: the record says which manifest a FRESH file is scored on."""
    rf, ff = Path(record_file), Path(for_file)
    if ff.exists():
        raise ManifestRecordError(
            f"{ff} exists: a record is started before its file is scored. Score the run into a "
            "fresh file"
        )
    if rf.exists():
        raise ManifestRecordError(f"{rf} exists: it is the record of an earlier scoring")
    rf.parent.mkdir(parents=True, exist_ok=True)
    rf.write_text(json.dumps({"file": ff.name}), encoding="utf-8")
    return record(rf, manifest)


def require_current(sidecar: str | Path, manifest: str | Path) -> dict:
    """For a reader: the last entry is the whole manifest as it stands, or raise."""
    last = _last(sidecar)
    n, sha = rows_digest(manifest)
    if (int(last["rows"]), last["sha256"]) != (n, sha):
        raise ManifestRecordError(
            f"{manifest}: {Path(sidecar).name} was last scored on {last['rows']} rows (recorded "
            f"{last.get('written', '?')}); the manifest has {n} rows now, or one of its rows "
            "changed. If rows were only appended, resume the rescore after checking the recorded "
            "rows with --check. Otherwise, score the run again into a fresh file"
        )
    return last


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--manifest", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true", help="first entry of a fresh eval file")
    mode.add_argument("--resume", action="store_true", help="check the last entry, add one")
    mode.add_argument("--check", action="store_true", help="check the last entry, write nothing")
    ap.add_argument("--new-for", metavar="FILE",
                    help="with --start: create the record for this score file, which has no "
                         "checkpoint sidecar and must not exist yet")  # fmt: skip
    a = ap.parse_args(argv)
    try:
        if a.new_for:
            if not a.start:
                raise ManifestRecordError("--new-for belongs to --start")
            entry = start_new(a.sidecar, a.manifest, a.new_for)
            print(f"recorded {entry['rows']} rows of {a.manifest} for {a.new_for}")
            return 0
        if a.check:
            last = check_resume(a.sidecar, a.manifest)
            print(f"the {last['rows']} recorded rows are still the first rows of the manifest")
            return 0
        if a.start and _read(a.sidecar).get(KEY):
            raise ManifestRecordError(
                f"{a.sidecar}: --start, but the sidecar already holds a record; a file that exists "
                "is resumed (--resume)"
            )
        if a.resume:
            _last(a.sidecar)  # a resume needs an earlier entry
        entry = record(a.sidecar, a.manifest)
        print(f"recorded {entry['rows']} rows of {a.manifest}")
        return 0
    except ManifestRecordError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
