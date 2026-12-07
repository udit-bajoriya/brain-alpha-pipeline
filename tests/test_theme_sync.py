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


def test_parse_live_users_self_themes_filters_power_pool_and_extracts_region_delay() -> None:
    payload = [
        {
            "id": "xD9qExD",
            "name": "D0 Theme",
            "multiplier": 2.0,
            "powerPool": False,
            "startDate": "2026-12-07",
            "endDate": "2027-01-03",
            "requirements": "Delay-0 Alphas in any region",
            "recommendedDatasets": [{"id": "ai_news_scores", "name": "AI News"}],
        },
        {
            "id": "lyvROvy",
            "name": "ASI/D1 Power Pool Dec`26",
            "multiplier": 1.0,
            "powerPool": True,
            "startDate": "2026-11-23",
            "endDate": "2026-12-20",
            "requirements": "<p>ASI region, Delay 1</p>",
            "recommendedDatasets": [
                {"id": "ai_news_scores", "name": "AI News"},
                {"id": "model207", "name": "Asian Insider"},
            ],
        },
    ]
    parsed = parse_brain_themes_payload(payload)
    assert len(parsed) == 1
    t = parsed[0]
    assert t["theme_id"] == "lyvROvy"
    assert t["region"] == "ASI"
    assert t["delay"] == 1
    assert t["universe"] == "MINVOL1M"
    assert t["eligible_datasets"] == ["ai_news_scores", "model207"]
    assert t["multiplier"] == 1.0


def test_extract_themes_from_check_matches_themes() -> None:
    from src.gateway.worker import extract_themes_from_alpha

    alpha_payload = {"id": "omRAKKz2", "themes": None}
    check_payload = {
        "is": {
            "checks": [
                {
                    "result": "WARNING",
                    "name": "MATCHES_THEMES",
                    "themes": [{"id": "lyvROvy", "multiplier": 1.0, "name": "ASI/D1 Power Pool Dec`26"}],
                }
            ]
        }
    }
    themes = extract_themes_from_alpha(alpha_payload, check_payload)
    assert len(themes) == 1
    assert themes[0]["id"] == "lyvROvy"
    assert themes[0]["multiplier"] == 1.0
