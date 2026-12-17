"""Opt-in deterministic UTF-8 JSON disk cache for LLM responses."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class DiskCache:
    """Atomic filesystem cache keyed by canonical SHA-256 digests of LLM requests.

    Keeps offline evaluation and development runs reproducible when explicitly enabled
    while writing entries atomically so interrupted runs never leave corrupt JSON.
    """

    def __init__(self, cache_dir: Path = Path("data/cache/llm")) -> None:
        """Configure the directory where cached JSON responses are stored."""
        self.cache_dir = Path(cache_dir)

    def make_key(self, payload: dict[str, Any]) -> str:
        """Return a deterministic SHA-256 hex digest for canonicalized JSON payload."""
        canonical = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        """Load and return the cached JSON dictionary for key, or None on a cache miss."""
        entry_path = self.cache_dir / f"{key}.json"
        if not entry_path.exists():
            return None
        data = json.loads(entry_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        """Write value as UTF-8 JSON atomically via a temporary file and os.replace."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.cache_dir / f"{key}.json"
        fd, tmp_name = tempfile.mkstemp(
            dir=self.cache_dir,
            prefix=f".{key}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(value, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
