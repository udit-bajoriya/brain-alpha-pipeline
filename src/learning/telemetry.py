"""Verified JSONL telemetry logger for Month 2+ LoRA fine-tuning (Phase 3)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TelemetryLogger:
    """Appends verified syntax-repair, decorrelation, and vault promotion events to JSONL."""

    def __init__(
        self,
        telemetry_dir: Path,
        *,
        max_bytes: int = 50 * 1024 * 1024,
        lora_min_examples: int = 250,
    ) -> None:
        self.telemetry_dir = Path(telemetry_dir)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.telemetry_dir / "verified_events.jsonl"
        self.max_bytes = max_bytes
        self.lora_min_examples = lora_min_examples

    def _rotate_if_needed(self) -> None:
        if self.log_path.exists() and self.log_path.stat().st_size >= self.max_bytes:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            archive = self.telemetry_dir / f"verified_events.{ts}.jsonl"
            self.log_path.rename(archive)

    def record_event(self, event_type: str, payload: dict[str, Any]) -> None:
        self._rotate_if_needed()
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")

    def record_syntax_repair(
        self,
        *,
        sim_id: str,
        broken_expr: str,
        error_msg: str,
        repaired_expr: str,
        model: str,
    ) -> None:
        self.record_event(
            "syntax_repair",
            {
                "sim_id": sim_id,
                "broken_expr": broken_expr,
                "error_msg": error_msg[:500],
                "repaired_expr": repaired_expr,
                "model": model,
            },
        )

    def record_decorrelation(
        self,
        *,
        sim_id: str,
        orig_expr: str,
        rewritten_expr: str,
        track: str,
    ) -> None:
        self.record_event(
            "decorrelation_rewrite",
            {
                "sim_id": sim_id,
                "orig_expr": orig_expr,
                "rewritten_expr": rewritten_expr,
                "track": track,
            },
        )

    def record_vault_promotion(
        self,
        *,
        sim_id: str,
        brain_alpha_id: str | None,
        track: str,
        dual_class_flag: str,
        sharpe: float | None,
        max_local_sc: float | None,
    ) -> None:
        self.record_event(
            "vault_promotion",
            {
                "sim_id": sim_id,
                "brain_alpha_id": brain_alpha_id,
                "track": track,
                "dual_class_flag": dual_class_flag,
                "sharpe": sharpe,
                "max_local_sc": max_local_sc,
            },
        )

    def get_stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        total = 0
        size_bytes = self.log_path.stat().st_size if self.log_path.exists() else 0
        if self.log_path.exists():
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    et = str(obj.get("event_type", "unknown"))
                    counts[et] = counts.get(et, 0) + 1
                    total += 1
        return {
            "total_events": total,
            "by_type": counts,
            "file_size_bytes": size_bytes,
            "lora_ready": total >= self.lora_min_examples,
            "lora_min_examples": self.lora_min_examples,
        }
