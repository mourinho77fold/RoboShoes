"""Persistent command attempts, including failures before a dataset frame exists."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid


class CommandAudit:
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"command_attempts_{uuid.uuid4().hex}.jsonl"
        self._handle = self.path.open("x", encoding="utf-8")

    def write(self, event, **fields):
        entry = {"event": event, "logged_monotonic_s": time.monotonic(), **fields}
        self._handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        self._handle.flush()
        # A send_attempt must reach disk before its potentially ambiguous write.
        os.fsync(self._handle.fileno())

    def close(self):
        self._handle.close()
