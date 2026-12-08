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
import httpx

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.expander import BlueprintExpander
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings, PROJECT_ROOT, get_settings
from src.db.pnl_store import PnLStore
from src.db.postgres import Database
from src.llm.hydrogen_batch import HydrogenBatchClient
from src.mining.decorrelator import Decorrelator, deterministic_decorrelation_rewrites
from src.mining.funnel import (
    FunnelEngine,
    compute_calendar_year_pnl_shares,
    compute_daily_dsr,
    crossover_expressions,
    has_strict_check_failure,
    mutate_single_dimension,
    passes_stage3_plateau,
)
from src.mining.hypothesis_sync import AUTO_END, AUTO_START, HypothesisSyncManager
from src.mining.paper_miner import PaperHypothesisMiner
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


def test_stage1_expander_neutralization_and_universe_matrix() -> None:
    settings = get_settings()
    validator = FastExprValidator()
    expander = BlueprintExpander(validator, settings.simulation_defaults)
    cands = expander.expand_blueprint(
        blueprint_id=uuid4(),
        track="POWER_POOL",
        template_expr="ts_rank({f1}, {d1})",
        region="ASI",
        universe="MINVOL1M",
        delay=1,
        slots={"f1": {"types": ["MATRIX"]}, "d1": [10, 20, 60]},
        fields_by_slot={
            "f1": [
                {"field_id": "fnd6_ebit", "field_type": "MATRIX", "coverage": 0.9},
                {"field_id": "anl4_eps", "field_type": "MATRIX", "coverage": 0.9},
            ]
        },
        neutralizations=["COUNTRY", "SUBINDUSTRY", "STATISTICAL"],
        universes=["MINVOL1M", "MINVOL10M"],
        max_candidates=18,
    )
    assert len(cands) == 18
    neuts = {c.settings_json["neutralization"] for c in cands}
    univs = {c.settings_json["universe"] for c in cands}
    assert neuts == {"COUNTRY", "SUBINDUSTRY", "STATISTICAL"}
    assert univs == {"MINVOL1M", "MINVOL10M"}
    assert len({c.settings_hash for c in cands}) == 6


@pytest.mark.asyncio
async def test_stage3_sweeps_respect_region_neutralizations_and_universes(tmp_path: Path) -> None:
    db_dsn = os.getenv(
        "POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test"
    )
    db = Database(db_dsn)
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

        settings = get_settings()
        pnl_store = PnLStore(tmp_path / "pnl", window_years=4, min_overlap_days=60)
        validator = FastExprValidator()
        funnel = FunnelEngine(settings, db, pnl_store, validator)

        asi_settings = {
            "instrumentType": "EQUITY",
            "region": "ASI",
            "universe": "MINVOL1M",
            "delay": 1,
            "neutralization": "COUNTRY",
            "decay": 4,
            "truncation": 0.08,
        }
        usa_settings = {
            **asi_settings,
            "region": "USA",
            "universe": "TOP3000",
            "neutralization": "SUBINDUSTRY",
        }
        expr = "ts_rank(close, 20)"
        canon = canonicalize(expr)

        asi_sid = await db.enqueue_simulation(
            {
                "track": "POWER_POOL",
                "stage": 2,
                "raw_expr": expr,
                "canonical_abs_hash": canon.canonical_abs_hash,
                "sign_bit": canon.sign_bit,
                "settings_hash": compute_settings_hash(asi_settings),
                "settings_json": asi_settings,
                "op_count_post_wrap": 1,
                "unique_field_count_post_wrap": 1,
            }
        )
        usa_sid = await db.enqueue_simulation(
            {
                "track": "REGULAR",
                "stage": 2,
                "raw_expr": expr,
                "canonical_abs_hash": canon.canonical_abs_hash,
                "sign_bit": canon.sign_bit,
                "settings_hash": compute_settings_hash(usa_settings),
                "settings_json": usa_settings,
                "op_count_post_wrap": 1,
                "unique_field_count_post_wrap": 1,
            }
        )
        assert asi_sid is not None and usa_sid is not None
        rows_by_id = {
            r["sim_id"]: r for r in await db.list_simulations_by_status(["QUEUED"])
        }
        asi_row = rows_by_id[asi_sid]
        usa_row = rows_by_id[usa_sid]

        asi_count = await funnel._enqueue_stage3_sweeps(asi_row)
        usa_count = await funnel._enqueue_stage3_sweeps(usa_row)
        assert asi_count > 0 and usa_count > 0

        queued = await db.list_simulations_by_status(["QUEUED"])
        asi_s3 = [q for q in queued if q["stage"] == 3 and q["settings_json"]["region"] == "ASI"]
        usa_s3 = [q for q in queued if q["stage"] == 3 and q["settings_json"]["region"] == "USA"]

        asi_neuts = {q["settings_json"]["neutralization"] for q in asi_s3}
        asi_univs = {q["settings_json"]["universe"] for q in asi_s3}
        usa_neuts = {q["settings_json"]["neutralization"] for q in usa_s3}
        usa_univs = {q["settings_json"]["universe"] for q in usa_s3}

        assert {"COUNTRY", "STATISTICAL", "REVERSION_AND_MOMENTUM", "CROWDING", "SUBINDUSTRY"}.issubset(asi_neuts)
        assert {"MINVOL1M", "MINVOL10M", "TOP500"}.issubset(asi_univs)
        assert "COUNTRY" not in usa_neuts
        assert "STATISTICAL" in usa_neuts
        assert {"TOP3000", "TOP2000", "TOP1000", "TOP500", "TOPSP500"}.issubset(usa_univs)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_simultaneous_multistage_claim_and_queued_count() -> None:
    db_dsn = os.getenv(
        "POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test"
    )
    db = Database(db_dsn)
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

        base_settings = {
            "instrumentType": "EQUITY",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.08,
        }
        sh = compute_settings_hash(base_settings)

        # Enqueue 12 POWER_POOL Stage 1, 5 REGULAR Stage 2, 5 REGULAR Stage 3
        for idx in range(12):
            expr = f"ts_rank(close, {10 + idx})"
            c = canonicalize(expr)
            await db.enqueue_simulation(
                {
                    "track": "POWER_POOL",
                    "stage": 1,
                    "raw_expr": expr,
                    "canonical_abs_hash": c.canonical_abs_hash,
                    "sign_bit": c.sign_bit,
                    "settings_hash": sh,
                    "settings_json": base_settings,
                    "op_count_post_wrap": 1,
                    "unique_field_count_post_wrap": 1,
                }
            )
        for stg in (2, 3):
            for idx in range(5):
                expr = f"ts_zscore(volume, {20 + stg * 10 + idx})"
                c = canonicalize(expr)
                await db.enqueue_simulation(
                    {
                        "track": "REGULAR",
                        "stage": stg,
                        "raw_expr": expr,
                        "canonical_abs_hash": c.canonical_abs_hash,
                        "sign_bit": c.sign_bit,
                        "settings_hash": sh,
                        "settings_json": base_settings,
                        "op_count_post_wrap": 1,
                        "unique_field_count_post_wrap": 1,
                    }
                )

        assert await db.count_queued_simulations(stage=1, track="POWER_POOL") == 12
        assert await db.count_queued_simulations(stage=2, track="REGULAR") == 5
        assert await db.count_queued_simulations(stage=3, track="REGULAR") == 5

        claimed = await db.claim_queued_simulations(limit=10, allowed_tracks=["REGULAR", "POWER_POOL"])
        assert len(claimed) == 10
        by_stage = {1: 0, 2: 0, 3: 0}
        for row in claimed:
            by_stage[int(row["stage"])] += 1

        # 30% of 10 -> 3 Stage 3, 3 Stage 2, remaining 4 Stage 1 claimed simultaneously
        assert by_stage == {3: 3, 2: 3, 1: 4}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_stage3_critic_repairs_and_learns_from_outcomes(tmp_path: Path) -> None:
    db_dsn = os.getenv(
        "POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test"
    )
    db = Database(db_dsn)
    try:
        await db.connect()
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unavailable: {exc}")

    class _FakeOllama:
        repair_temperature = 0.2
        model = "fake-critic"

        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def chat(self, prompt: str, **_kwargs: object) -> dict[str, object]:
            self.prompts.append(prompt)
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "diagnosis": "Short 5d window caused high turnover and low fitness.",
                            "repairs": [
                                {
                                    "strategy_tag": "ts_decay_wrap",
                                    "expr": "ts_decay_linear(rank(ts_delta(close, 20)), 10)",
                                    "decay": 12,
                                    "neutralization": "COUNTRY",  # invalid for USA -> falls back to parent SUBINDUSTRY
                                },
                                {
                                    "strategy_tag": "window_extend",
                                    "expr": "bad syntax ;;;",  # invalid -> filtered out by validator
                                },
                            ],
                        }
                    )
                }
            }

    try:
        await db.init_schema(PROJECT_ROOT / "sql" / "schema.sql")
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE critic_episodes, staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        settings = get_settings()
        pnl_store = PnLStore(tmp_path / "pnl", window_years=4, min_overlap_days=60)
        validator = FastExprValidator()
        fake_ollama = _FakeOllama()
        funnel = FunnelEngine(settings, db, pnl_store, validator, ollama=fake_ollama)  # type: ignore[arg-type]

        s_json = {
            "instrumentType": "EQUITY",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.08,
        }
        bad_expr = "rank(ts_delta(close, 5))"
        c_bad = canonicalize(bad_expr)
        sid = await db.enqueue_simulation(
            {
                "track": "REGULAR",
                "stage": 3,
                "raw_expr": bad_expr,
                "canonical_abs_hash": c_bad.canonical_abs_hash,
                "sign_bit": c_bad.sign_bit,
                "settings_hash": compute_settings_hash(s_json),
                "settings_json": s_json,
                "op_count_post_wrap": 2,
                "unique_field_count_post_wrap": 1,
            }
        )
        assert sid is not None
        await db.mark_simulation_completed(
            sid,
            {
                "brain_alpha_id": "NEAR_MISS_1",
                "sharpe": 1.89,
                "fitness": 0.61,
                "turnover": 0.82,
                "two_year_sharpe": 1.45,
                "is_checks_json": [
                    {"name": "HIGH_TURNOVER", "result": "FAIL"},
                    {"name": "LOW_FITNESS", "result": "FAIL"},
                ],
                "themes_json": [],
            },
        )

        promoted = await funnel.evaluate_stage3_survivors()
        assert promoted == []
        assert funnel._last_critic_repairs == 1

        queued_s2 = [
            q for q in await db.list_simulations_by_status(["QUEUED"]) if q["stage"] == 2
        ]
        assert len(queued_s2) == 1
        child = queued_s2[0]
        assert child["raw_expr"] == "ts_decay_linear(rank(ts_delta(close, 20)), 10)"
        assert child["settings_json"]["decay"] == 12
        # Invalid COUNTRY for USA was rejected; parent SUBINDUSTRY preserved
        assert child["settings_json"]["neutralization"] == "SUBINDUSTRY"

        # Complete child simulation with improved metrics -> critic resolves & learns reward
        await db.mark_simulation_completed(
            child["sim_id"],
            {
                "brain_alpha_id": "REPAIRED_1",
                "sharpe": 2.05,
                "fitness": 1.22,
                "turnover": 0.52,
                "two_year_sharpe": 1.65,
                "is_checks_json": [
                    {"name": "HIGH_TURNOVER", "result": "PASS"},
                    {"name": "LOW_FITNESS", "result": "PASS"},
                ],
                "themes_json": [],
            },
        )
        assert funnel.critic is not None
        learned = await funnel.critic.learn_from_outcomes()
        assert learned == 1

        lessons = await db.get_critic_lessons(
            failure_signature="HIGH_TURNOVER+LOW_FITNESS",
            track="REGULAR",
            region="USA",
        )
        assert len(lessons["strategies"]) == 1
        assert lessons["strategies"][0]["strategy_tag"] == "ts_decay_wrap"
        assert float(lessons["strategies"][0]["avg_reward"]) > 0.0
        assert lessons["best_examples"][0]["child_expr"] == child["raw_expr"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_idempotent_canonicalizer_stage3_round_robin_and_20pct_stage1_reserve() -> None:
    assert canonicalize("rank(rank(close))").canonical_abs_hash == canonicalize("rank(close)").canonical_abs_hash
    assert canonicalize("zscore(zscore(volume))").canonical_abs_hash == canonicalize("zscore(volume)").canonical_abs_hash

    db_dsn = os.getenv(
        "POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test"
    )
    db = Database(db_dsn)
    try:
        await db.connect()
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unavailable: {exc}")

    try:
        await db.init_schema(PROJECT_ROOT / "sql" / "schema.sql")
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE critic_episodes, staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        base_settings = {
            "instrumentType": "EQUITY",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.08,
        }
        sh = compute_settings_hash(base_settings)

        # Queue 10 Stage 1, 10 Stage 2, and 6 copies of Alpha A + 6 copies of Alpha B in Stage 3
        for idx in range(10):
            expr = f"ts_rank(close, {10 + idx})"
            c = canonicalize(expr)
            await db.enqueue_simulation(
                {
                    "track": "REGULAR",
                    "stage": 1,
                    "raw_expr": expr,
                    "canonical_abs_hash": c.canonical_abs_hash,
                    "sign_bit": c.sign_bit,
                    "settings_hash": sh,
                    "settings_json": base_settings,
                    "op_count_post_wrap": 1,
                    "unique_field_count_post_wrap": 1,
                }
            )
            expr2 = f"ts_zscore(volume, {20 + idx})"
            c2 = canonicalize(expr2)
            await db.enqueue_simulation(
                {
                    "track": "REGULAR",
                    "stage": 2,
                    "raw_expr": expr2,
                    "canonical_abs_hash": c2.canonical_abs_hash,
                    "sign_bit": c2.sign_bit,
                    "settings_hash": sh,
                    "settings_json": base_settings,
                    "op_count_post_wrap": 1,
                    "unique_field_count_post_wrap": 1,
                }
            )

        for alpha_idx, expr3 in enumerate(("ts_delta(returns, 5)", "ts_delta(open, 10)")):
            c3 = canonicalize(expr3)
            for dec in range(6):
                s3 = {**base_settings, "decay": dec}
                await db.enqueue_simulation(
                    {
                        "track": "POWER_POOL" if alpha_idx == 0 else "REGULAR",
                        "stage": 3,
                        "raw_expr": expr3,
                        "canonical_abs_hash": c3.canonical_abs_hash,
                        "sign_bit": c3.sign_bit,
                        "settings_hash": compute_settings_hash(s3),
                        "settings_json": s3,
                        "op_count_post_wrap": 1,
                        "unique_field_count_post_wrap": 1,
                    }
                )

        claimed = await db.claim_queued_simulations(limit=20, allowed_tracks=["REGULAR", "POWER_POOL"])
        assert len(claimed) == 20
        by_stage = {1: 0, 2: 0, 3: 0}
        s3_exprs: list[str] = []
        for row in claimed:
            by_stage[int(row["stage"])] += 1
            if int(row["stage"]) == 3:
                s3_exprs.append(row["raw_expr"])

        # Guaranteed >= 20% Stage 1 (here 8/20 = 40%), plus Stage 2 & Stage 3 simultaneously
        assert by_stage[1] >= 4
        assert by_stage == {1: 8, 2: 6, 3: 6}
        # Stage 3 round-robin pulls BOTH distinct expressions instead of 6 copies of Alpha A
        assert set(s3_exprs) == {"ts_delta(returns, 5)", "ts_delta(open, 10)"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_hypothesis_md_bidirectional_sync(tmp_path: Path) -> None:
    db_dsn = os.getenv(
        "POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test"
    )
    db = Database(db_dsn)
    try:
        await db.connect()
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unavailable: {exc}")

    class _FakeHypothesisOllama:
        repair_temperature = 0.2

        async def chat(self, prompt: str, **_kwargs: object) -> dict[str, object]:
            assert "User hypothesis:" in prompt
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "template_family": "news_vol_spike_rev",
                            "template_expr": "rank(ts_zscore({f1}, {d1}))",
                            "hypothesis": "News spike z-score predicts short-term reversal",
                            "slots": {"f1": {"types": ["MATRIX"]}, "d1": [10, 20]},
                        }
                    )
                }
            }

    try:
        await db.init_schema(PROJECT_ROOT / "sql" / "schema.sql")
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE critic_episodes, staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        await db.upsert_data_fields(
            [
                {
                    "field_id": "news_sentiment",
                    "dataset_id": "news85",
                    "region": "ASI",
                    "delay": 1,
                    "universe": "MINVOL1M",
                    "field_type": "MATRIX",
                    "coverage": 0.95,
                    "user_count": 50,
                },
                {
                    "field_id": "fnd6_ebit",
                    "dataset_id": "fundamental6",
                    "region": "USA",
                    "delay": 1,
                    "universe": "TOP3000",
                    "field_type": "MATRIX",
                    "coverage": 0.95,
                    "user_count": 50,
                },
            ]
        )

        hyp_path = tmp_path / "hypothesis.md"
        hyp_path.write_text(
            "# My Research Notes\n"
            "Keep this note untouched.\n\n"
            "- [ ] [POWER_POOL | ASI] group_rank(ts_zscore({f1}, {d1}), country) :: ASI sentiment IR\n"
            "- [ ] [REGULAR | USA] Test if 20-day news surprise z-score mean reverts\n\n"
            f"{AUTO_START}\nold placeholder\n{AUTO_END}\n",
            encoding="utf-8",
        )

        settings = get_settings()
        validator = FastExprValidator()
        syncer = HypothesisSyncManager(
            settings,
            db,
            validator,
            ollama=_FakeHypothesisOllama(),  # type: ignore[arg-type]
            hypothesis_path=hyp_path,
        )
        res = await syncer.sync(refresh_summary=True)
        assert res["user_sims_enqueued"] > 0
        assert res["summary_updated"] is True

        updated = hyp_path.read_text(encoding="utf-8")
        assert "Keep this note untouched." in updated
        assert "- [ ]" not in updated.split(AUTO_START, 1)[0]
        assert "- [x] [POWER_POOL | ASI]" in updated
        assert "- [x] [REGULAR | USA]" in updated
        assert "Active Blueprints & Hypotheses" in updated
        assert "user_asi_sentiment_ir" in updated or "user_news_vol_spike_rev" in updated

        bps = await db.list_blueprints()
        assert len(bps) == 2
        queued = await db.list_simulations_by_status(["QUEUED"])
        assert len(queued) == res["user_sims_enqueued"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_vault_gate_requires_live_brain_submittable_checks(tmp_path: Path) -> None:
    assert has_strict_check_failure([{"name": "LOW_ASI_JPN_SHARPE", "result": "FAIL"}])
    assert has_strict_check_failure([{"name": "LOW_ROBUST_UNIVERSE_RETURNS", "result": "FAIL"}])
    assert not has_strict_check_failure([{"name": "LOW_SHARPE", "result": "WARNING"}])

    class _MockResp:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.content = json.dumps(payload).encode("utf-8")

        def json(self) -> dict[str, object]:
            return self._payload

    class _FakeAuth:
        def __init__(self, routes: dict[str, dict[str, object]]) -> None:
            self.routes = routes

        async def request(self, _method: str, path: str) -> _MockResp:
            return _MockResp(200, self.routes.get(path, {}))

        async def request_with_202_poll(self, _method: str, path: str) -> _MockResp:
            return _MockResp(200, self.routes.get(path, {}))

    settings = get_settings()
    pnl_store = PnLStore(tmp_path / "pnl", window_years=4, min_overlap_days=60)

    bad_auth = _FakeAuth(
        {
            "/alphas/BAD_PP": {"classifications": [{"id": "DATA_USAGE:SINGLE_DATA_SET"}]},
            "/alphas/BAD_PP/check": {
                "is": {
                    "checks": [
                        {"name": "LOW_ASI_JPN_SHARPE", "result": "PASS"},
                        {"name": "POWER_POOL_CORRELATION", "result": "PASS"},
                    ]
                }
            },
            "/alphas/FAIL_CHK": {"classifications": [{"id": "POWER_POOL:POWER_POOL_ELIGIBLE"}]},
            "/alphas/FAIL_CHK/check": {
                "is": {"checks": [{"name": "LOW_ROBUST_UNIVERSE_RETURNS", "result": "FAIL"}]}
            },
            "/alphas/GOOD_PP": {"classifications": [{"id": "POWER_POOL:POWER_POOL_ELIGIBLE"}]},
            "/alphas/GOOD_PP/check": {
                "is": {
                    "checks": [
                        {"name": "LOW_SHARPE", "result": "WARNING"},
                        {"name": "POWER_POOL_CORRELATION", "result": "PASS"},
                    ]
                }
            },
            "/alphas/THEME_ONLY": {"classifications": [{"id": "DATA_USAGE:SINGLE_DATA_SET"}]},
            "/alphas/THEME_ONLY/check": {
                "is": {
                    "checks": [
                        {"name": "LOW_FITNESS", "result": "WARNING"},
                        {"name": "PURE_POWER_POOL_THEME", "result": "FAIL"},
                    ]
                }
            },
        }
    )
    gate = PortfolioGate(settings, None, pnl_store, auth=bad_auth)  # type: ignore[arg-type]

    # Missing POWER_POOL_ELIGIBLE classification at Sharpe 1.03 -> rejected
    st_bad_cls, corr_bad_cls = await gate._verify_brain_submittable(
        "BAD_PP", track="POWER_POOL", sharpe=1.03
    )
    assert st_bad_cls == "REJECTED" and not corr_bad_cls

    # Non-theme FAIL check -> rejected
    st_fail, corr_fail = await gate._verify_brain_submittable(
        "FAIL_CHK", track="POWER_POOL", sharpe=1.40
    )
    assert st_fail == "REJECTED" and not corr_fail

    # Only PURE_POWER_POOL_THEME failed -> THEME_HOLD so user can submit next month
    assert not has_strict_check_failure([{"name": "PURE_POWER_POOL_THEME", "result": "FAIL"}])
    st_theme, corr_theme = await gate._verify_brain_submittable(
        "THEME_ONLY", track="REGULAR", sharpe=1.91
    )
    assert st_theme == "THEME_HOLD" and not corr_theme

    # Eligible Power Pool + zero FAILs -> CANDIDATE
    st_good, corr_good = await gate._verify_brain_submittable(
        "GOOD_PP", track="POWER_POOL", sharpe=1.20
    )
    assert st_good == "CANDIDATE" and not corr_good


@pytest.mark.asyncio
async def test_paper_miner_fetches_validates_and_seeds_hypothesis_md(tmp_path: Path) -> None:
    db_dsn = os.getenv(
        "POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test"
    )
    db = Database(db_dsn)
    try:
        await db.connect()
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unavailable: {exc}")

    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.00001v1</id>
        <published>2025-01-10T00:00:00Z</published>
        <title>News Sentiment Diffusion Across Asian Equities</title>
        <summary>We document delayed cross-sectional equity return predictability from country-adjusted news sentiment persistence in Asian markets.</summary>
      </entry>
    </feed>"""

    openalex_json = {
        "results": [
            {
                "id": "https://openalex.org/W123456",
                "title": "Short Interest and Earnings Revisions",
                "doi": "https://doi.org/10.1000/test",
                "publication_date": "2024-06-01",
                "abstract_inverted_index": {
                    "Cross-sectional": [0],
                    "stock": [1],
                    "returns": [2],
                    "respond": [3],
                    "slowly": [4],
                    "to": [5],
                    "institutional": [6],
                    "sentiment": [7],
                    "shifts": [8],
                    "and": [9],
                    "revisions": [10],
                    "across": [11],
                    "global": [12],
                    "markets.": [13],
                },
            }
        ]
    }

    def transport_handler(request: httpx.Request) -> httpx.Response:
        if "arxiv.org" in request.url.host:
            return httpx.Response(200, text=arxiv_xml)
        if "openalex.org" in request.url.host:
            return httpx.Response(200, json=openalex_json)
        return httpx.Response(404)

    class _FakePaperOllama:
        async def chat(self, prompt: str, **_kwargs: object) -> dict[str, object]:
            assert "Abstract:" in prompt
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "ideas": [
                                {
                                    "track": "POWER_POOL",
                                    "region": "ASI",
                                    "expr": "group_rank(ts_decay_linear(aggregate_sentiment_total, 10), country)",
                                    "hypothesis": "Smoothed country-neutral news sentiment predicts Asian equity outperformance.",
                                },
                                {
                                    "track": "REGULAR",
                                    "region": "USA",
                                    "expr": "rank(nonexistent_hallucinated_field)",
                                    "hypothesis": "Should be filtered out because field is not in DB.",
                                },
                            ]
                        }
                    )
                }
            }

    try:
        await db.init_schema(PROJECT_ROOT / "sql" / "schema.sql")
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE mined_papers, critic_episodes, staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        await db.upsert_data_fields(
            [
                {
                    "field_id": "aggregate_sentiment_total",
                    "dataset_id": "news85",
                    "region": "ASI",
                    "delay": 1,
                    "universe": "MINVOL1M",
                    "field_type": "MATRIX",
                    "coverage": 0.90,
                    "user_count": 40,
                }
            ]
        )

        hyp_path = tmp_path / "hypothesis.md"
        settings = get_settings()
        validator = FastExprValidator()
        miner = PaperHypothesisMiner(
            settings,
            db,
            validator,
            _FakePaperOllama(),  # type: ignore[arg-type]
            hypothesis_path=hyp_path,
            transport=httpx.MockTransport(transport_handler),
        )

        res1 = await miner.mine_papers(limit=1, auto_sync=True)
        assert res1["papers_mined"] == 1
        assert res1["ideas_appended"] == 1
        assert res1["sims_enqueued"] > 0

        text = hyp_path.read_text(encoding="utf-8")
        assert "aggregate_sentiment_total" in text
        assert "nonexistent_hallucinated_field" not in text
        assert "Recently Mined Research Papers" in text
        assert "News Sentiment Diffusion Across Asian Equities" in text

        # Second pass skips already-mined arXiv paper and mines OpenAlex paper cleanly
        res2 = await miner.mine_papers(limit=2, auto_sync=True)
        assert res2["papers_mined"] == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_concept_retirement_scraps_vaulted_and_exhausted_stage3_concepts(tmp_path: Path) -> None:
    db_dsn = os.getenv(
        "POSTGRES_TEST_DSN", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha_test"
    )
    db = Database(db_dsn)
    try:
        await db.connect()
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unavailable: {exc}")

    try:
        await db.init_schema(PROJECT_ROOT / "sql" / "schema.sql")
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE mined_papers, critic_episodes, staging_vault, simulations, blueprints, submitted_alphas, powerpool_themes, data_fields, datasets, gateway_state RESTART IDENTITY CASCADE"
            )

        settings = PipelineSettings(
            project_root=PROJECT_ROOT, data_dir=tmp_path, pnl_dir=tmp_path / "pnl"
        )
        pnl_store = PnLStore(tmp_path / "pnl", window_years=4, min_overlap_days=60)
        validator = FastExprValidator()
        funnel = FunnelEngine(settings, db, pnl_store, validator)

        base_settings = {
            "instrumentType": "EQUITY",
            "region": "ASI",
            "universe": "MINVOL1M",
            "delay": 1,
            "neutralization": "COUNTRY",
            "decay": 4,
            "truncation": 0.08,
        }

        # 1. Vaulted concept -> retired
        won_expr = "group_rank(ts_corr(close, volume, 20), country)"
        c_won = canonicalize(won_expr)
        won_sid = await db.enqueue_simulation(
            {
                "track": "POWER_POOL",
                "stage": 3,
                "raw_expr": won_expr,
                "canonical_abs_hash": c_won.canonical_abs_hash,
                "sign_bit": c_won.sign_bit,
                "settings_hash": compute_settings_hash(base_settings),
                "settings_json": base_settings,
                "op_count_post_wrap": 2,
                "unique_field_count_post_wrap": 2,
            }
        )
        assert won_sid is not None
        await db.mark_simulation_completed(
            won_sid, {"brain_alpha_id": "WON1", "sharpe": 1.80, "fitness": 1.10, "turnover": 0.25}
        )
        await db.upsert_staging_vault(
            {
                "sim_id": won_sid,
                "brain_alpha_id": "WON1",
                "track": "POWER_POOL",
                "dual_class_flag": "PURE_PP",
                "status": "CANDIDATE",
            }
        )

        # 2. Exhausted dead-end Stage 3 concept (>= 8 completed, 0 Vault, 0 unresolved critic) -> retired
        dead_expr = "group_neutralize(ts_rank(close, 30), sector)"
        c_dead = canonicalize(dead_expr)
        for dec in range(8):
            s_d = {**base_settings, "decay": dec}
            sid_d = await db.enqueue_simulation(
                {
                    "track": "POWER_POOL",
                    "stage": 3,
                    "raw_expr": dead_expr,
                    "canonical_abs_hash": c_dead.canonical_abs_hash,
                    "sign_bit": c_dead.sign_bit,
                    "settings_hash": compute_settings_hash(s_d),
                    "settings_json": s_d,
                    "op_count_post_wrap": 2,
                    "unique_field_count_post_wrap": 1,
                }
            )
            assert sid_d is not None
            await db.mark_simulation_completed(
                sid_d, {"brain_alpha_id": f"DEAD{dec}", "sharpe": 0.90, "fitness": 0.30, "turnover": 0.50}
            )
            await db.mark_funnel_processed(sid_d)

        outcomes = await db.get_stage3_concept_outcomes("POWER_POOL")
        assert won_expr in outcomes["vaulted_exprs"]
        assert dead_expr in outcomes["exhausted_exprs"]

        retired = await funnel._retired_skeletons("POWER_POOL")
        # Lookback variant of won_expr shares the same skeleton -> also retired!
        from src.mining.funnel import _expr_skeleton

        assert _expr_skeleton("group_rank(ts_corr(close, volume, 60), country)") in retired
        assert _expr_skeleton(dead_expr) in retired
    finally:
        await db.close()
