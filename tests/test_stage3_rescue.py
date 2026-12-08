"""Unit & Postgres tests for Japan Robustness & Investability Constrained Stage 3 rescue router."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.expander import BlueprintExpander, prefer_country_wrappers
from src.ast_engine.validator import FastExprValidator
from src.config import PROJECT_ROOT, get_settings
from src.db.postgres import Database
from src.mining.rescue import (
    Stage3RescueRouter,
    classify_near_miss,
    replace_outer_rank_with_country,
    wrap_fields_with_group_backfill,
)


def test_classify_near_miss_jpn_ic_and_disqualifiers() -> None:
    base = {"track": "POWER_POOL", "sharpe": 1.45, "rescue_depth": 0}

    jpn = classify_near_miss(
        {
            **base,
            "is_checks_json": [
                {"name": "LOW_ASI_JPN_SHARPE", "result": "FAIL"},
                {"name": "LOW_ROBUST_UNIVERSE_RETURNS", "result": "FAIL"},
            ],
        }
    )
    assert jpn.needs_jpn_rescue and not jpn.needs_ic_rescue and jpn.rescue_reason == "JPN_ONLY"

    ic = classify_near_miss(
        {
            **base,
            "is_checks_json": [{"name": "LOW_INVESTABILITY_CONSTRAINED_SHARPE", "result": "FAIL"}],
        }
    )
    assert ic.needs_ic_rescue and not ic.needs_jpn_rescue and ic.rescue_reason == "IC_ONLY"

    both = classify_near_miss(
        {
            **base,
            "is_checks_json": [
                {"name": "LOW_ASI_JPN_SHARPE", "result": "FAIL"},
                {"name": "LOW_INVESTABILITY_CONSTRAINED_SHARPE", "result": "FAIL"},
            ],
        }
    )
    assert both.needs_jpn_rescue and both.needs_ic_rescue and both.rescue_reason == "JPN_AND_IC"

    # Hard structural failure disqualifies rescue
    disq = classify_near_miss(
        {
            **base,
            "is_checks_json": [
                {"name": "LOW_ASI_JPN_SHARPE", "result": "FAIL"},
                {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"},
            ],
        }
    )
    assert disq.rescue_reason is None

    # Non-recursion guard blocks rescue_depth >= 1
    rec = classify_near_miss(
        {
            **base,
            "rescue_depth": 1,
            "is_checks_json": [{"name": "LOW_ASI_JPN_SHARPE", "result": "FAIL"}],
        }
    )
    assert rec.rescue_reason is None


def test_upstream_regions_defaults_and_country_wrapper_expansion() -> None:
    settings = get_settings()
    assert settings.regions["ASI"]["maxTrade"] == "ON"
    assert settings.regions["ASI"]["truncation"] == 0.03
    assert settings.regions["GLB"]["maxTrade"] == "ON"
    assert settings.regions["GLB"]["truncation"] == 0.03
    assert "COUNTRY" in settings.regions["ASI"]["neutralizations"]
    assert "COUNTRY" in settings.regions["GLB"]["neutralizations"]

    assert prefer_country_wrappers("rank(ts_delta(close, 10))") == "group_rank(ts_delta(close, 10), country)"
    assert prefer_country_wrappers("zscore(close) - rank(volume)") == "group_zscore(close, country) - group_rank(volume, country)"

    val = FastExprValidator()
    exp = BlueprintExpander(val, settings.simulation_defaults, region_defaults=settings.regions)
    cands = exp.expand_blueprint(
        blueprint_id=uuid4(),
        track="POWER_POOL",
        template_expr="rank(ts_delta({f1}, {d1}))",
        region="ASI",
        universe="MINVOL1M",
        delay=1,
        slots={"f1": {"types": ["MATRIX"]}, "d1": [10]},
        fields_by_slot={"f1": [{"field_id": "sentiment_score", "field_type": "MATRIX", "coverage": 0.95}]},
        neutralizations=["COUNTRY", "SUBINDUSTRY"],
        truncation=0.08,  # clamped to ASI 0.03
        max_candidates=4,
    )
    assert len(cands) == 2
    assert all(c.raw_expr.startswith("group_rank(") and "country)" in c.raw_expr for c in cands)
    assert all(c.settings_json["maxTrade"] == "ON" for c in cands)
    assert all(c.settings_json["truncation"] == 0.03 for c in cands)


def test_rescue_ast_rewrites_respect_power_pool_caps_and_adv20_gating() -> None:
    val = FastExprValidator(max_ops_post_wrap=8, max_unique_fields=3)
    expr = "rank(ts_zscore(news_sent, 20))"
    swapped = replace_outer_rank_with_country(expr)
    assert swapped == "group_rank(ts_zscore(news_sent, 20), country)"
    rep_swapped = val.validate(swapped, track="POWER_POOL", stage=3)
    assert rep_swapped.valid and rep_swapped.op_count_post_wrap == 2 and rep_swapped.unique_field_count_post_wrap == 1

    # group_backfill adds 0 net ops
    bf = wrap_fields_with_group_backfill(expr, set(val.grouping_fields), days=60)
    assert bf == "rank(ts_zscore(group_backfill(news_sent, country, 60), 20))"
    rep_bf = val.validate(bf, track="POWER_POOL", stage=3)
    assert rep_bf.valid and rep_bf.op_count_post_wrap == 2

    # Build candidates with vs without adv20
    settings = get_settings()
    router = Stage3RescueRouter(settings, None, val)  # type: ignore[arg-type]
    sim = {
        "track": "POWER_POOL",
        "raw_expr": expr,
        "settings_json": {
            "instrumentType": "EQUITY",
            "region": "ASI",
            "universe": "MINVOL1M",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.03,
            "maxTrade": "ON",
        },
    }
    cls_ic = classify_near_miss(
        {
            **sim,
            "sharpe": 1.35,
            "is_checks_json": [{"name": "LOW_INVESTABILITY_CONSTRAINED_SHARPE", "result": "FAIL"}],
        }
    )
    cands_no_adv = router.build_rescue_candidates(sim, cls_ic, has_adv20=False)
    cands_with_adv = router.build_rescue_candidates(sim, cls_ic, has_adv20=True)
    assert not any("adv20" in e for e, _ in cands_no_adv)
    assert any("adv20" in e for e, _ in cands_with_adv)


@pytest.mark.asyncio
async def test_rescue_router_db_budget_dedup_and_non_recursion() -> None:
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

        await db.upsert_data_fields(
            [
                {
                    "field_id": "adv20",
                    "dataset_id": "pv1",
                    "region": "ASI",
                    "delay": 1,
                    "universe": "MINVOL1M",
                    "field_type": "MATRIX",
                    "coverage": 1.0,
                    "user_count": 100,
                }
            ]
        )

        settings = get_settings()
        val = FastExprValidator()
        router = Stage3RescueRouter(settings, db, val)
        base_settings = {
            "instrumentType": "EQUITY",
            "region": "ASI",
            "universe": "MINVOL1M",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.08,
        }
        expr = "rank(ts_zscore(news_sent, 20))"
        c = canonicalize(expr)
        sid = await db.enqueue_simulation(
            {
                "track": "POWER_POOL",
                "stage": 3,
                "raw_expr": expr,
                "canonical_abs_hash": c.canonical_abs_hash,
                "sign_bit": c.sign_bit,
                "settings_hash": compute_settings_hash(base_settings),
                "settings_json": base_settings,
                "op_count_post_wrap": 2,
                "unique_field_count_post_wrap": 1,
            }
        )
        assert sid is not None
        await db.mark_simulation_completed(
            sid,
            {
                "brain_alpha_id": "ASI_FAIL_1",
                "sharpe": 1.45,
                "fitness": 0.85,
                "turnover": 0.35,
                "is_checks_json": [
                    {"name": "LOW_ASI_JPN_SHARPE", "result": "FAIL"},
                    {"name": "LOW_INVESTABILITY_CONSTRAINED_SHARPE", "result": "FAIL"},
                ],
            },
        )
        parent_row = {
            r["sim_id"]: r for r in await db.list_simulations_by_status(["COMPLETED"])
        }[sid]

        enq1 = await router.rescue_near_misses([parent_row])
        max_cap = int(settings.funnel["stage3_rescue"]["max_rescue_sims"])
        assert 1 <= enq1 <= max_cap

        # Dedup check: calling again on same parent enqueues 0 duplicates
        enq_dup = await router.rescue_near_misses([parent_row])
        assert enq_dup == 0

        # Non-recursion check: rescued children have rescue_depth=1 and cannot trigger another rescue
        queued = await db.list_simulations_by_status(["QUEUED"])
        assert len(queued) == enq1
        assert all(int(q["rescue_depth"]) == 1 and q["rescue_reason"] == "JPN_AND_IC" for q in queued)
        assert await router.rescue_near_misses([{**queued[0], "sharpe": 1.5, "is_checks_json": parent_row["is_checks_json"]}]) == 0

        stats = await db.get_rescue_conversion_stats()
        assert len(stats) == 1 and stats[0]["rescue_reason"] == "JPN_AND_IC" and stats[0]["cnt"] == enq1
    finally:
        await db.close()
