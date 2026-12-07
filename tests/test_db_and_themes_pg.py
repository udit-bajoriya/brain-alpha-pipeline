"""PostgreSQL 16 integration tests for schema, dedup, ThemeSyncManager, and fail-safe."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.config import PipelineSettings, PROJECT_ROOT
from src.db.pnl_store import PnLStore
from src.db.postgres import Database
from src.gateway.brain_client import BrainAuthManager
from src.mining.theme_sync import ThemeSyncManager


@pytest.mark.asyncio
async def test_postgres_theme_sync_canary_expiry_and_failsafe(tmp_path: Path, monkeypatch) -> None:
    dsn = os.getenv("POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test")
    db = Database(dsn)
    try:
        await db.connect()
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unavailable: {exc}")

    monkeypatch.setenv("BRAIN_EMAIL", "test@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "secret")
    monkeypatch.setenv("BRAIN_COOKIE_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")

    try:
        await db.init_schema(PROJECT_ROOT / "sql" / "schema.sql")
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        soon_date = (date.today() + timedelta(days=1)).isoformat()
        healthy_date = (date.today() + timedelta(days=15)).isoformat()
        expired_date = (date.today() - timedelta(days=1)).isoformat()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/authentication":
                return httpx.Response(201, headers={"Set-Cookie": "t=xyz; Path=/"})
            if request.url.path == "/users/self":
                return httpx.Response(200, json={"id": "u1"})
            if request.url.path in ("/themes", "/users/self/themes"):
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": "th_active",
                                "name": "Active Theme",
                                "region": "USA",
                                "delay": 1,
                                "universe": "TOP3000",
                                "datasets": ["fundamental6"],
                                "endDate": healthy_date,
                                "multiplier": 1.25,
                            },
                            {
                                "id": "th_soon",
                                "name": "Expiring Soon",
                                "region": "USA",
                                "delay": 1,
                                "universe": "TOP3000",
                                "datasets": ["fundamental6"],
                                "endDate": soon_date,
                                "multiplier": 1.0,
                            },
                            {
                                "id": "th_expired",
                                "name": "Already Expired",
                                "region": "USA",
                                "delay": 1,
                                "universe": "TOP3000",
                                "datasets": ["fundamental6"],
                                "endDate": expired_date,
                                "multiplier": 1.0,
                            },
                        ]
                    },
                )
            if request.url.path == "/simulations" and request.method == "POST":
                return httpx.Response(201, headers={"Location": "/simulations/canary_1"})
            if request.url.path == "/simulations/canary_1":
                return httpx.Response(200, json={"status": "COMPLETE", "alpha": "CANARY_A1"})
            if request.url.path == "/alphas/CANARY_A1":
                return httpx.Response(
                    200,
                    json={
                        "id": "CANARY_A1",
                        "themes": [{"id": "th_active", "multiplier": 1.25}],
                    },
                )
            return httpx.Response(404)

        settings = PipelineSettings(
            project_root=PROJECT_ROOT,
            data_dir=tmp_path,
            cookie_store_path=tmp_path / "cookies.enc",
        )
        settings.theme_sync.themes_override_path = str(tmp_path / "no_override.yaml")
        settings.notifications = {"macos_sound_alert": False}

        auth = BrainAuthManager(settings, db=db, transport=httpx.MockTransport(handler))
        try:
            await auth.ensure_authenticated()
            mgr = ThemeSyncManager(settings, db, auth)
            report = await mgr.sync_themes()

            assert report.verified_active == 1
            assert report.expiring_soon == 1
            assert report.expired == 1
            assert report.power_pool_paused is False

            themes_by_id = {t["theme_id"]: t for t in await db.list_themes()}
            assert themes_by_id["th_active"]["status"] == "VERIFIED_ACTIVE"
            assert themes_by_id["th_soon"]["status"] == "EXPIRING_SOON"
            assert themes_by_id["th_expired"]["status"] == "EXPIRED"

            # Verify dedup + partial unique index retry behavior
            canon = canonicalize("rank(close)")
            s_json = {"region": "USA", "universe": "TOP3000", "delay": 1}
            s_hash = compute_settings_hash(s_json)
            sid1 = await db.enqueue_simulation(
                {
                    "track": "REGULAR",
                    "stage": 1,
                    "raw_expr": "rank(close)",
                    "canonical_abs_hash": canon.canonical_abs_hash,
                    "sign_bit": canon.sign_bit,
                    "settings_hash": s_hash,
                    "settings_json": s_json,
                    "op_count_post_wrap": 1,
                    "unique_field_count_post_wrap": 1,
                }
            )
            assert sid1 is not None
            # Duplicate active sim is deduplicated
            sid_dup = await db.enqueue_simulation(
                {
                    "track": "REGULAR",
                    "stage": 1,
                    "raw_expr": "rank(close)",
                    "canonical_abs_hash": canon.canonical_abs_hash,
                    "sign_bit": canon.sign_bit,
                    "settings_hash": s_hash,
                    "settings_json": s_json,
                    "op_count_post_wrap": 1,
                    "unique_field_count_post_wrap": 1,
                }
            )
            assert sid_dup is None

            # Failing sim allows re-insertion under partial unique index
            await db.mark_simulation_failed(sid1, "FAILED_SYNTAX", "bad")
            sid_retry = await db.enqueue_simulation(
                {
                    "track": "REGULAR",
                    "stage": 1,
                    "raw_expr": "rank(close)",
                    "canonical_abs_hash": canon.canonical_abs_hash,
                    "sign_bit": canon.sign_bit,
                    "settings_hash": s_hash,
                    "settings_json": s_json,
                    "op_count_post_wrap": 1,
                    "unique_field_count_post_wrap": 1,
                }
            )
            assert sid_retry is not None
        finally:
            await auth.close()
    finally:
        await db.close()
