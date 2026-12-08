"""Uniqueness, AC Marginal Theme Combo IR, Vault promotion & auto-rescore."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.ast_engine.parser import IdentifierNode, iter_nodes, parse_expr
from src.config import PipelineSettings
from src.db.pnl_store import PnLStore
from src.db.postgres import Database
from src.gateway.brain_client import BrainAuthManager
from src.mining.decorrelator import Decorrelator


def _extract_non_grouping_fields(expr: str, grouping_fields: set[str]) -> list[str]:
    try:
        ast = parse_expr(expr)
    except Exception:
        return []
    return sorted(
        {
            n.name
            for n in iter_nodes(ast)
            if isinstance(n, IdentifierNode)
            and n.name not in grouping_fields
            and n.name.lower() not in {"true", "false", "gaussian", "uniform", "cauchy"}
        }
    )


class PortfolioGate:
    """Enforces local SC, optional BRAIN PC check, AC Combo IR, and Staging Vault promotion."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        pnl_store: PnLStore,
        auth: BrainAuthManager | None = None,
        decorrelator: Decorrelator | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.pnl_store = pnl_store
        self.auth = auth
        self.decorrelator = decorrelator

    async def evaluate_and_promote(self, survivors: list[dict[str, Any]]) -> dict[str, int]:
        promoted = 0
        theme_held = 0
        sent_to_decorrelator = 0
        combo_cfg = self.settings.funnel.get("combo_ir", {})
        cost_bps = float(combo_cfg.get("turnover_cost_bps", 10.0))
        reg_sc_cap = float(self.settings.regular.max_local_sc)
        pp_sc_cap = float(self.settings.power_pool.max_local_sc)
        grouping = set(self.settings.power_pool.grouping_fields)

        for sim in survivors:
            region = str(sim["settings_json"]["region"])
            track = sim["track"]
            alpha_id = sim.get("brain_alpha_id")
            cand_df = self.pnl_store.load_region(region, candidate=True)
            cand_series = cand_df[alpha_id] if (alpha_id and alpha_id in cand_df.columns) else None

            submitted_all = await self.db.list_submitted_alphas(region=region)
            sc_ids = [s["brain_alpha_id"] for s in submitted_all if s["in_sc_pool"]]
            max_sc = (
                self.pnl_store.max_local_self_correlation(region, cand_series, sc_ids)
                if cand_series is not None and sc_ids
                else 0.0
            )
            sc_val = float(max_sc) if max_sc is not None else 0.0
            sc_limit = pp_sc_cap if track == "POWER_POOL" else reg_sc_cap

            if sc_val >= sc_limit:
                if self.decorrelator is not None:
                    sent_to_decorrelator += await self.decorrelator.decorrelate_near_miss(sim)
                continue

            vault_status, corr_failed = await self._verify_brain_submittable(
                alpha_id,
                track=track,
                sharpe=float(sim.get("sharpe") or 0.0),
                theme_hold_hint=bool(sim.get("_theme_hold_hint", False)),
            )
            if vault_status == "REJECTED":
                if corr_failed and self.decorrelator is not None:
                    sent_to_decorrelator += await self.decorrelator.decorrelate_near_miss(sim)
                continue

            ac_ir: float | None = None
            if track == "POWER_POOL" and cand_series is not None:
                active_combo_ids = [
                    s["brain_alpha_id"]
                    for s in submitted_all
                    if s["in_active_combo"]
                    and (sim.get("theme_id") is None or s.get("theme_id") == sim.get("theme_id"))
                ]
                ac_ir = self.pnl_store.compute_ac_marginal_combo_ir(
                    region,
                    cand_series,
                    candidate_turnover=float(sim.get("turnover") or 0.10),
                    active_combo_ids=active_combo_ids,
                    turnover_cost_bps=cost_bps,
                )

            pc_score = await self._fetch_pc_score(alpha_id)
            dual_class = await self._classify_dual_class(
                sim, sc_val=sc_val, region=region, grouping_fields=grouping
            )

            await self.db.upsert_staging_vault(
                {
                    "sim_id": sim["sim_id"],
                    "brain_alpha_id": alpha_id,
                    "track": track,
                    "theme_id": sim.get("theme_id"),
                    "dual_class_flag": dual_class,
                    "max_local_sc": sc_val,
                    "pc_score": pc_score,
                    "ac_marginal_combo_ir": ac_ir,
                    "rationale_text": None,
                    "status": vault_status,
                }
            )
            if vault_status == "THEME_HOLD":
                theme_held += 1
            else:
                promoted += 1

        if promoted > 0:
            await self.db.rerank_staging_vault()
        return {
            "promoted": promoted,
            "theme_held": theme_held,
            "decorrelated": sent_to_decorrelator,
        }

    async def _verify_brain_submittable(
        self,
        alpha_id: str | None,
        *,
        track: str,
        sharpe: float,
        theme_hold_hint: bool = False,
    ) -> tuple[str, bool]:
        """Return ('CANDIDATE' | 'THEME_HOLD' | 'REJECTED', corr_failed) from live BRAIN /check."""
        if not alpha_id or self.auth is None:
            return ("THEME_HOLD" if theme_hold_hint else "CANDIDATE"), False
        try:
            alpha_resp = await self.auth.request("GET", f"/alphas/{alpha_id}")
            chk_resp = await self.auth.request_with_202_poll("GET", f"/alphas/{alpha_id}/check")
        except Exception:
            return "REJECTED", False

        if chk_resp.status_code != 200 or not chk_resp.content:
            return "REJECTED", False

        checks = (chk_resp.json().get("is") or {}).get("checks") or []
        quota_only = {"REGULAR_SUBMISSION", "POWER_POOL_SUBMISSION"}
        theme_only = {"PURE_POWER_POOL_THEME", "MATCHES_THEMES"}
        failed_names = {
            str(c.get("name", "")).upper()
            for c in checks
            if str(c.get("result", "")).upper() == "FAIL"
        } - quota_only
        non_theme_fails = failed_names - theme_only
        if non_theme_fails:
            corr_failed = any(
                n in non_theme_fails
                for n in ("SELF_CORRELATION", "PROD_CORRELATION", "POWER_POOL_CORRELATION")
            )
            return "REJECTED", corr_failed

        if failed_names & theme_only:
            return "THEME_HOLD", False

        if track == "POWER_POOL" and alpha_resp.status_code == 200 and alpha_resp.content:
            cls_ids = {
                str(c.get("id", "")).upper()
                for c in (alpha_resp.json().get("classifications") or [])
                if isinstance(c, dict)
            }
            reg_floor = float(
                (self.settings.funnel.get("stage3") or {}).get("regular_sharpe_floor", 1.58)
            )
            if "POWER_POOL:POWER_POOL_ELIGIBLE" not in cls_ids and sharpe < reg_floor:
                return "REJECTED", False

        return ("THEME_HOLD" if theme_hold_hint else "CANDIDATE"), False

    async def _fetch_pc_score(self, alpha_id: str | None) -> float | None:
        if not alpha_id or self.auth is None:
            return None
        try:
            resp = await self.auth.request_with_202_poll("GET", f"/alphas/{alpha_id}/correlations/prod")
            if resp.status_code == 200 and resp.content:
                val = resp.json().get("max")
                return float(val) if val is not None else None
        except Exception:
            return None
        return None

    async def _classify_dual_class(
        self,
        sim: dict[str, Any],
        *,
        sc_val: float,
        region: str,
        grouping_fields: set[str],
    ) -> str:
        if sim["track"] != "POWER_POOL":
            return "REGULAR"
        sharpe = float(sim.get("sharpe") or 0.0)
        reg_floor = float(self.settings.funnel.get("stage3", {}).get("regular_sharpe_floor", 1.58))
        reg_sc = float(self.settings.regular.max_local_sc)
        if sharpe >= reg_floor and sc_val < reg_sc:
            return "PP_REGULAR"

        fields = _extract_non_grouping_fields(sim["raw_expr"], grouping_fields)
        if len(fields) == 1:
            uc_map = await self.db.list_dataset_user_counts(region)
            # Check if field's dataset is low-crowding Atom-eligible
            f_rows = await self.db.query_fields(
                region=region,
                delay=int(sim["settings_json"]["delay"]),
                universe=str(sim["settings_json"]["universe"]),
                field_ids=fields,
                limit=1,
            )
            if f_rows:
                ds = f_rows[0]["dataset_id"]
                if uc_map.get(ds, 999999) < 100:
                    return "PP_ATOM"

        return "PURE_PP"


async def rescore_staging_vault(
    db: Database,
    pnl_store: PnLStore,
    settings: PipelineSettings,
    *,
    region: str | None = None,
) -> int:
    """Recompute max_local_sc and ac_marginal_combo_ir for all active Staging Vault rows."""
    vault_rows = await db.list_staging_vault(region=region, status="CANDIDATE")
    if not vault_rows:
        return 0

    submitted_all = await db.list_submitted_alphas(region=region)
    combo_cfg = settings.funnel.get("combo_ir", {})
    cost_bps = float(combo_cfg.get("turnover_cost_bps", 10.0))

    rescored = 0
    for row in vault_rows:
        row_region = str(row.get("region") or region or "USA")
        cand_df = pnl_store.load_region(row_region, candidate=True)
        alpha_id = row.get("brain_alpha_id")
        if not alpha_id or alpha_id not in cand_df.columns:
            continue
        cand_series: pd.Series = cand_df[alpha_id]

        sc_ids = [
            s["brain_alpha_id"]
            for s in submitted_all
            if s["region"] == row_region and s["in_sc_pool"]
        ]
        max_sc = pnl_store.max_local_self_correlation(row_region, cand_series, sc_ids)

        ac_ir: float | None = None
        if row["track"] == "POWER_POOL":
            active_combo_ids = [
                s["brain_alpha_id"]
                for s in submitted_all
                if s["region"] == row_region
                and s["in_active_combo"]
                and (row.get("theme_id") is None or s.get("theme_id") == row.get("theme_id"))
            ]
            ac_ir = pnl_store.compute_ac_marginal_combo_ir(
                row_region,
                cand_series,
                candidate_turnover=float(row.get("turnover") or 0.10),
                active_combo_ids=active_combo_ids,
                turnover_cost_bps=cost_bps,
            )

        await db.update_vault_scores(row["vault_id"], max_sc, ac_ir)
        rescored += 1
    if rescored > 0:
        await db.rerank_staging_vault()
    return rescored
