"""Unit & Postgres tests for Phase 2 funnel, DSR, decorrelation, vault gate & Hydrogen batch."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings, PROJECT_ROOT
from src.db.pnl_store import PnLStore
from src.db.postgres import Database
from src.llm.hydrogen_batch import HydrogenBatchClient
from src.mining.decorrelator import Decorrelator, deterministic_decorrelation_rewrites
from src.mining.funnel import (
    FunnelEngine,
    compute_calendar_year_pnl_shares,
    compute_daily_dsr,
    crossover_expressions,
    mutate_single_dimension,
    passes_stage3_plateau,
)
from src.mining.portfolio_gate import PortfolioGate


def test_dsr_and_stage3_plateau_and_calendar_year_checks() -> None:
    rng = np.random.default_rng(123)
    # 10 years daily returns with annualized Sharpe ~ 2.4
    strong_daily = rng.normal(0.0015, 0.01, size=2520)
    dsr_strong = compute_daily_dsr(
        strong_daily, effective_trials_n=120, sharpe_variance_across_trials=0.002
    )
    assert dsr_strong > 0.95

    weak_daily = rng.normal(0.0001, 0.01, size=2520)
    dsr_weak = compute_daily_dsr(
        weak_daily, effective_trials_n=120, sharpe_variance_across_trials=0.002
    )
    assert dsr_weak < 0.50

    # Relative plateau works for Power Pool Sharpe 1.25 (not hardcoded > 1.4!)
    assert passes_stage3_plateau(
        1.25, [1.05, 1.12], track="POWER_POOL", relative_retention=0.78, power_pool_floor=1.00
    )
    assert not passes_stage3_plateau(
        1.25, [0.95, 1.12], track="POWER_POOL", relative_retention=0.78, power_pool_floor=1.00
    )

    # Calendar year share with negative year still bounds max positive concentration
    dates = pd.to_datetime(
        ["2021-06-01", "2022-06-01", "2023-06-01", "2024-06-01", "2025-06-01"]
    )
    s = pd.Series([30.0, 30.0, 30.0, 30.0, -20.0], index=dates)
    ys = compute_calendar_year_pnl_shares(s)
    assert abs(ys["max_year_share"] - 0.25) < 1e-9


def test_ga_crossover_mutation_and_decorrelator_budget() -> None:
    rng = random.Random(7)
    expr1 = "group_neutralize(ts_rank(close, 20), subindustry)"
    expr2 = "rank(ts_zscore(volume, 60))"

    child = crossover_expressions(expr1, expr2, rng)
    assert child is not None
    val = FastExprValidator()
    assert val.validate(child, track="REGULAR", stage=2).valid

    mutated = mutate_single_dimension(expr1, rng)
    assert mutated is not None and mutated != expr1
    assert val.validate(mutated, track="POWER_POOL", stage=2).valid

    rewrites = deterministic_decorrelation_rewrites("rank(ts_delta(close, 20))")
    assert any("zscore" in r or "ts_zscore" in r for r in rewrites)
    assert any("ts_regression" in r for r in rewrites)


@pytest.mark.asyncio
async def test_phase2_sign_flip_vault_promotion_and_hydrogen_budget(tmp_path: Path) -> None:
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
                "TRUNCATE staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        pnl_store = PnLStore(tmp_path / "pnl", window_years=4, min_overlap_days=60)
        settings = PipelineSettings(project_root=PROJECT_ROOT, data_dir=tmp_path, pnl_dir=tmp_path / "pnl")
        validator = FastExprValidator()
        funnel = FunnelEngine(settings, db, pnl_store, validator)
        gate = PortfolioGate(settings, db, pnl_store, decorrelator=Decorrelator(db, validator))

        # 1. Insert completed negative-Sharpe Stage 1 sim -> triggers -alpha sign-flip
        s_json = {"instrumentType": "EQUITY", "region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.08}
        expr_neg = "rank(close) - rank(open)"
        c_neg = canonicalize(expr_neg)
        sid_neg = await db.enqueue_simulation(
            {
                "track": "POWER_POOL",
                "stage": 1,
                "raw_expr": expr_neg,
                "canonical_abs_hash": c_neg.canonical_abs_hash,
                "sign_bit": c_neg.sign_bit,
                "settings_hash": compute_settings_hash(s_json),
                "settings_json": s_json,
                "op_count_post_wrap": 3,
                "unique_field_count_post_wrap": 2,
            }
        )
        assert sid_neg is not None
        await db.mark_simulation_completed(
            sid_neg,
            {
                "brain_alpha_id": "NEG_A1",
                "sharpe": -0.75,
                "fitness": -0.3,
                "turnover": 0.25,
                "is_checks_json": [],
                "themes_json": [],
            },
        )
        flips = await funnel.process_stage1_completions()
        assert flips == 1
        queued = await db.list_simulations_by_status(["QUEUED"])
        assert any(q["raw_expr"] == "rank(open) - rank(close)" and q["is_sign_flip_child"] for q in queued)

        # 2. Insert completed Stage 3 survivor -> evaluates & promotes into staging_vault
        rng = np.random.default_rng(99)
        dates = pd.date_range("2021-01-04", periods=1000, freq="B")
        cand_ret = pd.Series(rng.normal(2500.0, 10000.0, size=1000), index=dates)
        pnl_store.upsert_returns("USA", "S3_WIN", cand_ret, candidate=True)

        expr_s3 = "group_neutralize(ts_rank(close, 20), subindustry)"
        c_s3 = canonicalize(expr_s3)
        sid_s3 = await db.enqueue_simulation(
            {
                "track": "REGULAR",
                "stage": 3,
                "raw_expr": expr_s3,
                "canonical_abs_hash": c_s3.canonical_abs_hash,
                "sign_bit": c_s3.sign_bit,
                "settings_hash": compute_settings_hash(s_json),
                "settings_json": s_json,
                "op_count_post_wrap": 2,
                "unique_field_count_post_wrap": 1,
            }
        )
        assert sid_s3 is not None
        await db.mark_simulation_completed(
            sid_s3,
            {
                "brain_alpha_id": "S3_WIN",
                "sharpe": 1.85,
                "fitness": 1.25,
                "turnover": 0.18,
                "two_year_sharpe": 1.45,
                "is_checks_json": [{"name": "LOW_SHARPE", "result": "PASS"}],
                "themes_json": [],
            },
        )
        survivors = await funnel.evaluate_stage3_survivors()
        assert len(survivors) == 1
        gate_res = await gate.evaluate_and_promote(survivors)
        assert gate_res["promoted"] == 1
        vault = await db.list_staging_vault(status="CANDIDATE")
        assert len(vault) == 1
        assert vault[0]["brain_alpha_id"] == "S3_WIN"
        assert vault[0]["dual_class_flag"] == "REGULAR"

        # 3. Verify HydrogenBatchClient daily token budget enforcement & JSON schema parsing
        hb = HydrogenBatchClient(settings, db, validator)
        sample_json = json.dumps(
            {
                "blueprints": [],
                "decorrelation_rewrites": [],
                "vault_rationales": [
                    {
                        "sim_id": str(sid_s3),
                        "rationale_text": "Cross-sectional subindustry-neutralized 20-day price rank captures short-term mean reversion while controlling sector factor exposure.",
                    }
                ],
            }
        )
        parsed = hb.parse_batch_json(sample_json)
        assert len(parsed.vault_rationales) == 1

        # Exhaust budget and confirm client halts cleanly
        await db.set_gateway_state(
            "hydrogen_token_budget",
            {"date": pd.Timestamp.today().date().isoformat(), "tokens_used": 15000},
        )
        blocked_summary = await hb.generate_and_apply_daily_batch()
        assert blocked_summary.provider == "budget_exhausted"
    finally:
        await db.close()
