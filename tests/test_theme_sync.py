"""Unit tests for Automated Power Pool Theme Sync, canary checks & expiry guard (Item 5)."""

from __future__ import annotations

from datetime import date, timedelta

from src.mining.theme_sync import parse_brain_themes_payload


def test_parse_brain_themes_payload_normalizes_variants() -> None:
    end = (date.today() + timedelta(days=1)).isoformat()
    payload = {
        "results": [
            {
                "id": "pp_theme_1",
                "name": "USA Earnings Momentum",
                "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY"},
                "datasets": ["earnings1", "analyst4"],
                "startDate": "2026-12-01",
                "endDate": end,
                "multiplier": 1.5,
            }
        ]
    }
    parsed = parse_brain_themes_payload(payload)
    assert len(parsed) == 1
    t = parsed[0]
    assert t["theme_id"] == "pp_theme_1"
    assert t["region"] == "USA"
    assert t["delay"] == 1
    assert t["eligible_datasets"] == ["earnings1", "analyst4"]
    assert t["required_neutralization"] == "SUBINDUSTRY"
    assert t["multiplier"] == 1.5
    assert t["end_date"] == date.fromisoformat(end)
