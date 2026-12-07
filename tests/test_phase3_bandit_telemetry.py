"""Unit & PostgreSQL tests for Phase 3 Discounted Factorized LinUCB & LoRA Telemetry."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.config import PipelineSettings, PROJECT_ROOT
from src.db.pnl_store import PnLStore
from src.db.postgres import Database
from src.learning.bandit import (
    BanditEngine,
    TrackBanditModel,
    build_feature_dict,
    canonical_dataset_pair_key,
    compute_crowding_prior,
    compute_drawdown_overlap,
    compute_power_pool_reward,
    compute_regular_reward,
)
from src.learning.telemetry import TelemetryLogger


def test_factorized_features_rewards_and_dynamic_expansion() -> None:
    assert canonical_dataset_pair_key(["ds_c", "ds_a", "ds_b"]) == ("ds_a", "ds_b", "ds_c")

    feats1 = build_feature_dict(
        region="USA",
        template_family="pp_ts_rank",
        dataset_ids=["ds_b", "ds_a", "ds_c"],
        current_submitted_count=4,
    )
    assert "rx_tpl:USA|pp_ts_rank" in feats1
    assert "rx_ds:USA|ds_a" in feats1
    assert "ds_pair:ds_a|ds_b" in feats1
    assert "ds_pair:ds_a|ds_c" in feats1

    model = TrackBanditModel.empty("REGULAR", gamma=0.99)
    reg_r = compute_regular_reward(
        fitness=1.2,
        two_year_sharpe=1.4,
        is_sharpe=1.8,
        max_local_sc=0.25,
        crowding_prior=0.10,
    )
    assert reg_r > 0.70

    pp_r = compute_power_pool_reward(
        delta_ac_combo_ir=0.35,
        max_theme_corr=0.20,
        drawdown_overlap_penalty=0.15,
        turnover=0.21,
    )
    assert pp_r > 0.25

    model.update(feats1, reg_r)
    assert model.episode_count == 1

    # Adding a brand-new dataset dynamically expands A and b while preserving prior weights
    feats2 = build_feature_dict(
        region="EUR",
        template_family="reg_reversion",
        dataset_ids=["ds_new"],
        current_submitted_count=0,
    )
    ucb_new, unc_new = model.score(feats2)
    _, unc_seen = model.score(feats1)
    assert unc_new > unc_seen
    assert np.isfinite(ucb_new)

    crowd = compute_crowding_prior(
        {"d1": {"user_count": 5000.0, "dataset_pc_pass_rate": 0.2}}
    )
    assert abs(crowd - 0.8) < 1e-9


def test_drawdown_overlap_and_telemetry_rotation(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-01", periods=50, freq="B")
    cand = pd.Series([-100.0] * 50, index=dates)
    pool = pd.DataFrame({"A1": [-100.0] * 50}, index=dates)
    dd = compute_drawdown_overlap(cand, pool, ["A1"])
    assert dd > 0.90

    tlog = TelemetryLogger(tmp_path / "tel", max_bytes=400, lora_min_examples=2)
    tlog.record_syntax_repair(
        sim_id="s1",
        broken_expr="rank(close",
        error_msg="Missing )",
        repaired_expr="rank(close)",
        model="brain-local",
    )
    tlog.record_vault_promotion(
        sim_id="s2",
        brain_alpha_id="A2",
        track="REGULAR",
        dual_class_flag="REGULAR",
        sharpe=1.9,
        max_local_sc=0.25,
    )
    stats = tlog.get_stats()
    assert stats["total_events"] >= 1


@pytest.mark.asyncio
async def test_postgres_episode_level_bandit_update_and_ranking(tmp_path: Path) -> None:
    dsn = os.getenv("POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test")
    db = Database(dsn)
    try:
        await db.connect()
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unavailable: {exc}")

    try:
        await db.init_schema(PROJECT_ROOT / "sql" / "schema.sql")
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE bandit_state, staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        settings = PipelineSettings(project_root=PROJECT_ROOT, data_dir=tmp_path, pnl_dir=tmp_path / "pnl")
        pnl_store = PnLStore(tmp_path / "pnl")
        bandit = BanditEngine(settings, db, pnl_store)

        bp_id = await db.insert_blueprint(
            {
                "track": "REGULAR",
                "template_family": "reg_ts_regression_residual",
                "template_expr": "rank(ts_regression({f1}, {f2}, 20, rettype=0))",
                "hypothesis": "Idiosyncratic residual signal test hypothesis.",
                "region": "USA",
                "universe": "TOP3000",
                "delay": 1,
                "dataset_ids": ["pv1"],
            }
        )
        s_json = {"instrumentType": "EQUITY", "region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.08}
        c = canonicalize("rank(ts_regression(close, vwap, 20, rettype=0))")
        sid = await db.enqueue_simulation(
            {
                "blueprint_id": bp_id,
                "track": "REGULAR",
                "stage": 1,
                "raw_expr": "rank(ts_regression(close, vwap, 20, rettype=0))",
                "canonical_abs_hash": c.canonical_abs_hash,
                "sign_bit": c.sign_bit,
                "settings_hash": compute_settings_hash(s_json),
                "settings_json": s_json,
                "op_count_post_wrap": 2,
                "unique_field_count_post_wrap": 2,
            }
        )
        assert sid is not None
        await db.mark_simulation_completed(
            sid,
            {
                "brain_alpha_id": "EP_A1",
                "sharpe": 1.60,
                "fitness": 0.90,
                "turnover": 0.25,
                "two_year_sharpe": 1.35,
            },
        )
        await db.mark_funnel_processed(sid)

        updated = await bandit.update_completed_episodes(limit=10)
        assert updated == 1

        # Second call must not double-update the same episode
        assert await bandit.update_completed_episodes(limit=10) == 0

        loaded = await bandit.load_model("REGULAR")
        assert loaded.episode_count == 1
        assert "ds:pv1" in loaded.feature_names

        ranked = await bandit.rank_blueprints(
            [
                {"template_family": "reg_ts_regression_residual", "region": "USA", "dataset_ids": ["pv1"]},
                {"template_family": "unseen_family", "region": "EUR", "dataset_ids": ["fnd6"]},
            ],
            track="REGULAR",
        )
        assert len(ranked) == 2
    finally:
        await db.close()
