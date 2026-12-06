"""Resumable per-(variant, seed) JSON checkpoint store with SHA-256 provenance checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class CheckpointStore:
    """Atomic JSON checkpoint store keyed by ``(variant, seed)`` with config provenance."""

    def __init__(self, root_dir: str | Path, provenance_hash: str) -> None:
        self.root_dir = Path(root_dir)
        self.provenance_hash = provenance_hash
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, variant: str, seed: int) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in variant)
        return self.root_dir / f"{safe}_seed{seed}.json"

    def load(
        self, variant: str, seed: int, *, verify_provenance: bool = True
    ) -> dict[str, Any] | None:
        path = self.path_for(variant, seed)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        if verify_provenance:
            stored_hash = payload.get("_provenance_hash")
            if stored_hash is not None and stored_hash != self.provenance_hash:
                return None
        result = payload.get("run", payload)
        return result if isinstance(result, dict) else None

    def save(self, variant: str, seed: int, run_payload: dict[str, Any]) -> Path:
        path = self.path_for(variant, seed)
        tmp = path.with_suffix(".json.tmp")
        envelope = {
            "_provenance_hash": self.provenance_hash,
            "variant": variant,
            "seed": seed,
            "run": run_payload,
        }
        tmp.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        tmp.replace(path)
        return path
