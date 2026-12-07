"""Verified JSONL telemetry logger for Month 2+ LoRA fine-tuning."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TelemetryLogger:
    """Appends verified syntax-repair and decorrelation examples to JSONL."""

    def __init__(self, telemetry_dir: Path) -> None:
        self.telemetry_dir = Path(telemetry_dir)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.telemetry_dir / "verified_events.jsonl"

    def record_event(self, event_type: str, payload: dict[str, Any]) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
