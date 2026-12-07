"""Parquet daily-return and NaN-safe correlation parity tests (FIX-06 & FIX-08)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.db.pnl_store import (
    PnLStore,
    masked_pearson_corr,
    pnl_records_to_daily_returns,
)


def test_leading_flat_zeros_are_masked_before_diff() -> None:
    """Newer datasets emit leading 0.0 cumulative PnL; diff() must not emit 0.0."""
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    # 5 days of flat 0.0 before dataset starts reporting, then active PnL
    cum_pnl = [0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 150.0, 120.0, 180.0, 210.0]
    records = [(d.strftime("%Y-%m-%d"), v) for d, v in zip(dates, cum_pnl)]

    daily = pnl_records_to_daily_returns(records, mask_leading_flat_zeros=True)
    # First 5 masked to NaN + index 5 becomes NaN after .diff()
    assert daily.iloc[:6].isna().all()
    assert np.allclose(daily.iloc[6:].to_numpy(), [50.0, -30.0, 60.0, 30.0])


def test_nan_safe_masked_intersection_matches_true_overlap_corr(tmp_path: Path) -> None:
    """Correlation must use mean/std strictly over overlapping non-NaN trading days."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-03", periods=400, freq="B")

    base = rng.normal(0.0, 1000.0, size=400)
    noise = rng.normal(0.0, 300.0, size=400)

    # Alpha A has full 400-day history; Alpha B only starts at day 220 (newer dataset)
    cum_a = np.cumsum(base)
    cum_b = np.zeros(400)
    cum_b[220:] = np.cumsum(base[220:] + noise[220:] + 500.0)

    ret_a = pnl_records_to_daily_returns(
        [(d.strftime("%Y-%m-%d"), float(v)) for d, v in zip(dates, cum_a)]
    )
    ret_b = pnl_records_to_daily_returns(
        [(d.strftime("%Y-%m-%d"), float(v)) for d, v in zip(dates, cum_b)]
    )

    store = PnLStore(tmp_path / "pnl", window_years=4, min_overlap_days=60)
    store.upsert_returns("USA", "A_EXISTING", ret_a)

    corrs = store.compute_pairwise_correlations("USA", ret_b, ["A_EXISTING"])
    assert len(corrs) == 1
    expected, overlap = masked_pearson_corr(ret_b.to_numpy(), ret_a.to_numpy(), min_overlap_days=60)
    assert overlap == 179
    assert abs(corrs[0].correlation - expected) < 1e-12

    # Zero-filled series would have severely distorted correlation; masked stays accurate (> 0.90)
    assert corrs[0].correlation > 0.90


def test_candidate_store_isolated_from_sc_pool_and_ac_combo_ir(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2023-01-02", periods=252, freq="B")

    r1 = pd.Series(rng.normal(2000.0, 10000.0, size=252), index=dates)
    r2 = pd.Series(rng.normal(2500.0, 10000.0, size=252), index=dates)
    cand = pd.Series(rng.normal(3500.0, 9000.0, size=252), index=dates)

    store = PnLStore(tmp_path / "pnl", window_years=4, min_overlap_days=60)
    store.upsert_returns("USA", "SUB_1", r1, candidate=False)
    store.upsert_returns("USA", "SUB_2", r2, candidate=False)
    store.upsert_returns("USA", "CAND_1", cand, candidate=True)

    # Candidate returns must not appear in submitted pool
    sub_df = store.load_region("USA", candidate=False)
    assert "CAND_1" not in sub_df.columns
    assert set(sub_df.columns) == {"SUB_1", "SUB_2"}

    # Only SUB_1 in sc_pool mask
    sc = store.max_local_self_correlation("USA", cand, ["SUB_1"])
    assert sc is not None and -1.0 <= sc <= 1.0

    # AC marginal combo IR adds positive value for uncorrelated positive-IR candidate
    delta_ir = store.compute_ac_marginal_combo_ir(
        "USA",
        cand,
        candidate_turnover=0.10,
        active_combo_ids=["SUB_1", "SUB_2"],
        turnover_cost_bps=5.0,
    )
    assert np.isfinite(delta_ir)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_brain_self_corr_parity_within_tolerance(tmp_path: Path) -> None:
    """Live integration test against up to 10 submitted BRAIN alphas (within +/- 0.02)."""
    from src.config import get_settings
    from src.gateway.brain_client import BrainAuthManager

    settings = get_settings()
    if not (os.getenv("BRAIN_EMAIL") and os.getenv("BRAIN_PASSWORD")):
        pytest.skip("BRAIN credentials not configured for live integration parity test")
    auth = BrainAuthManager(settings)
    await auth.ensure_authenticated()
    try:
        resp = await auth.request("GET", "/users/self/alphas", params={"status": "ACTIVE", "limit": 10})
        alphas = resp.json().get("results", [])
        if len(alphas) < 2:
            pytest.skip("Need at least 2 active submitted alphas on BRAIN to check parity")

        store = PnLStore(tmp_path / "live_pnl", window_years=4, min_overlap_days=60)
        checked = 0
        for alpha in alphas:
            if checked >= 10:
                break
            aid = alpha["id"]
            region = alpha["settings"]["region"]
            corr_resp = await auth.request_with_202_poll("GET", f"/alphas/{aid}/correlations/self")
            if corr_resp.status_code != 200 or not corr_resp.content:
                continue
            corr_json = corr_resp.json()
            records = corr_json.get("records") or []
            props = [p["name"] for p in corr_json.get("schema", {}).get("properties", [])]
            if not records or "correlation" not in props:
                continue
            id_idx = props.index("id")
            corr_idx = props.index("correlation")

            df = store.load_region(region)
            if aid not in df.columns:
                pnl_resp = await auth.request_with_202_poll("GET", f"/alphas/{aid}/recordsets/pnl")
                if pnl_resp.status_code != 200 or not pnl_resp.content:
                    continue
                store.upsert_returns(region, aid, pnl_records_to_daily_returns(pnl_resp.json().get("records", [])))
                df = store.load_region(region)

            for rec in records[:2]:
                if checked >= 10:
                    break
                other_id = str(rec[id_idx])
                brain_corr = rec[corr_idx]
                if brain_corr is None or other_id == aid:
                    continue
                if other_id not in df.columns:
                    op_resp = await auth.request_with_202_poll("GET", f"/alphas/{other_id}/recordsets/pnl")
                    if op_resp.status_code != 200 or not op_resp.content:
                        continue
                    store.upsert_returns(region, other_id, pnl_records_to_daily_returns(op_resp.json().get("records", [])))
                    df = store.load_region(region)

                pair = store.compute_pairwise_correlations(region, df[aid], [other_id])
                if not pair:
                    continue
                local_corr = pair[0].correlation
                assert abs(local_corr - float(brain_corr)) <= 0.02, (
                    f"{aid} vs {other_id}: local={local_corr:.4f} vs brain={float(brain_corr):.4f}"
                )
                checked += 1

        assert checked > 0
    finally:
        await auth.close()
