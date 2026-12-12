"""Append-only, content-free progress events shared with the dashboard process."""

from __future__ import annotations

import json
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def default_event_path() -> Path:
    return Path(tempfile.gettempdir()) / "openpts-live-monitor" / "kashmir-progress.jsonl"


class LiveProgress:
    """Thread-safe JSONL progress sink; event writes never contain prompts/messages."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_event_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._run_id: str | None = None
        self.path.write_text("", encoding="utf-8")

    def start_run(self, run_id: str, *, model: str, backend: str, max_turns: int) -> None:
        self._run_id = run_id
        self.emit("run_started", run_id=run_id, model=model, backend=backend, max_turns=max_turns)

    def emit(self, event: str, **details: Any) -> None:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self._run_id,
            "event": event,
            **details,
        }
        try:
            line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            with self._lock:
                with self.path.open("a", encoding="utf-8", newline="\n") as output:
                    output.write(line + "\n")
                    output.flush()
        except Exception:
            # The monitor is observational and must never change evaluation behavior.
            return

    def __call__(self, event: str, **details: Any) -> None:
        self.emit(event, **details)
