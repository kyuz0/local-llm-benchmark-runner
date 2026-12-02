from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..errors import BenchmarkError


TRACE_VERSION = "coding-agent-v1"
_ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = _ROOT / "data" / f"{TRACE_VERSION}.jsonl"
PROVENANCE_PATH = _ROOT / "data" / f"{TRACE_VERSION}.provenance.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_provenance() -> dict[str, Any]:
    try:
        provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BenchmarkError(f"cannot load pinned trace provenance: {error}") from error
    if provenance.get("trace_id") != TRACE_VERSION:
        raise BenchmarkError("trace provenance identity does not match the workload")
    if provenance.get("trace_sha256") != _sha256_file(TRACE_PATH):
        raise BenchmarkError("pinned trace hash does not match its provenance")
    return provenance


_PROVENANCE = _load_provenance()


def fixture_token(identity: str) -> str:
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def trace_identity() -> dict[str, Any]:
    """Identity of the licensed raw-text corpus used for Completion prompts."""

    return {
        "version": TRACE_VERSION,
        "trace_sha256": str(_PROVENANCE["trace_sha256"]),
        "provenance_sha256": _sha256_file(PROVENANCE_PATH),
        "source": _PROVENANCE["source"],
    }
