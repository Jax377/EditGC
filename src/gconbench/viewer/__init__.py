"""GConBench viewer.

Static HTML+JS frontend served by stdlib ThreadingHTTPServer for inspecting
generated pairs. Launch via ``python -m gconbench.viewer --run-id ...`` or the
``gconbench-view`` console script.

The viewer is read-only: it consumes a run's ``manifest.jsonl`` and
``failures.jsonl``, builds an in-memory scene-grouped JSON, and streams
images straight from ``GCONBENCH_DATA_ROOT``. No write endpoints.
"""

from __future__ import annotations

from gconbench.viewer.server import run_server

__all__ = ["run_server"]
