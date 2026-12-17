"""Simulation worker state machine: QUEUED -> IN_FLIGHT -> POLLING -> COMPLETED/FAILED."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from src.ast_engine.canonicalizer import canonicalize
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings
from src.db.pnl_store import PnLStore, pnl_records_to_daily_returns
from src.db.postgres import Database
from src.gateway.brain_client import BrainAuthManager, PersonaAuthPausedError
from src.gateway.multi_sim import MultiSimSubmitter
from src.learning.bandit import BanditEngine
from src.learning.error_memory import ErrorMemoryStore
from src.learning.telemetry import TelemetryLogger
from src.llm.ollama_client import OllamaClient
from src.mining.decorrelator import Decorrelator
from src.mining.funnel import FunnelEngine
from src.mining.hypothesis_sync import HypothesisSyncManager
from src.mining.paper_miner import PaperHypothesisMiner
from src.mining.portfolio_gate import PortfolioGate
from src.mining.profiler import BrainProfiler


def extract_themes_from_alpha(
    alpha_payload: dict[str, Any],
    check_payload: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    direct = alpha_payload.get("themes")
    if isinstance(direct, list) and direct:
        return direct
    for src_blk in (check_payload or {}, alpha_payload):
        checks = (src_blk.get("is") or {}).get("checks") or src_blk.get("checks") or []
        for chk in checks:
            if str(chk.get("name", "")).upper() == "MATCHES_THEMES" and isinstance(chk.get("themes"), list):
                if chk["themes"]:
                    return chk["themes"]
    return []


def extract_alpha_metrics(
    alpha_payload: dict[str, Any],
    check_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    is_block = alpha_payload.get("is") or {}
    checks = (
        ((check_payload or {}).get("is") or {}).get("checks")
        or is_block.get("checks")
        or alpha_payload.get("checks")
        or []
    )
    return {
        "brain_alpha_id": alpha_payload.get("id"),
        "sharpe": is_block.get("sharpe"),
        "fitness": is_block.get("fitness"),
        "turnover": is_block.get("turnover"),
        "returns": is_block.get("returns"),
        "drawdown": is_block.get("drawdown"),
        "margin": is_block.get("margin"),
        "two_year_sharpe": _extract_check_value(checks, "LOW_2Y_SHARPE"),
        "sub_universe_sharpe": _extract_check_value(checks, "LOW_SUB_UNIVERSE_SHARPE"),
        "investability_sharpe": _extract_check_value(checks, "LOW_INVESTABILITY_CONSTRAINED_SHARPE"),
        "is_checks_json": checks,
        "themes_json": extract_themes_from_alpha(alpha_payload, check_payload),
    }


def _extract_check_value(checks: list[dict[str, Any]], check_name: str) -> float | None:
    for chk in checks:
        if chk.get("name") == check_name and chk.get("value") is not None:
            try:
                return float(chk["value"])
            except (TypeError, ValueError):
                return None
    return None


class SimulationWorker:
    """Drives queued simulations, polls completions, and routes syntax failures to repair."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        pnl_store: PnLStore,
        auth: BrainAuthManager,
        submitter: MultiSimSubmitter,
        validator: FastExprValidator,
        error_memory: ErrorMemoryStore,
        ollama: OllamaClient | None = None,
        max_repair_attempts: int = 2,
        funnel: FunnelEngine | None = None,
        portfolio_gate: PortfolioGate | None = None,
        bandit: BanditEngine | None = None,
        telemetry: TelemetryLogger | None = None,
        profiler: BrainProfiler | None = None,
        hypothesis_sync: HypothesisSyncManager | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.pnl_store = pnl_store
        self.auth = auth
        self.submitter = submitter
        self.validator = validator
        self.error_memory = error_memory
        self.ollama = ollama
        self.max_repair_attempts = max_repair_attempts
        self.funnel = funnel or FunnelEngine(settings, db, pnl_store, validator, ollama=ollama)
        decorrelator = Decorrelator(db, validator, ollama=ollama)
        self.portfolio_gate = portfolio_gate or PortfolioGate(
            settings, db, pnl_store, auth=auth, decorrelator=decorrelator
        )
        self.bandit = bandit or BanditEngine(settings, db, pnl_store)
        self.telemetry = telemetry or TelemetryLogger(settings.telemetry_dir)
        self.profiler = profiler or BrainProfiler(settings, db, pnl_store, auth)
        self.hypothesis_sync = hypothesis_sync or HypothesisSyncManager(
            settings, db, validator, ollama=ollama
        )
        self.paper_miner = (
            PaperHypothesisMiner(settings, db, validator, ollama) if ollama is not None else None
        )
        self._cycle_count = 0

    async def allowed_tracks(self) -> list[str]:
        tracks = []
        if self.settings.regular.enabled:
            tracks.append("REGULAR")
        if self.settings.power_pool.enabled:
            pp_state = await self.db.get_gateway_state("power_pool_track") or {}
            if not pp_state.get("paused", False):
                tracks.append("POWER_POOL")
        return tracks

    async def run_once(self, batch_limit: int = 20) -> dict[str, int]:
        stats = {"submitted": 0, "completed": 0, "failed_syntax": 0, "repaired": 0, "requeued": 0}
        if self.auth.state == "AUTH_PAUSED":
            return stats

        tracks = await self.allowed_tracks()
        if not tracks:
            return stats

        # Resume any previously POLLING simulations first
        await self._poll_outstanding(stats)

        try:
            user_ideas = await self.hypothesis_sync.ingest_user_ideas()
            if user_ideas:
                stats["user_ideas"] = user_ideas
        except Exception:
            pass

        pm_cfg = self.settings.funnel.get("paper_miner", {})
        if self.paper_miner is not None and bool(pm_cfg.get("enabled", True)):
            try:
                now_dt = datetime.now(timezone.utc)
                cooldown_sec = max(10, int(pm_cfg.get("cooldown_minutes", 30))) * 60
                pm_state = await self.db.get_gateway_state("last_paper_mine") or {}
                last_ts = pm_state.get("timestamp")
                elapsed_ok = True
                if isinstance(last_ts, str):
                    try:
                        elapsed_ok = (now_dt - datetime.fromisoformat(last_ts)).total_seconds() >= cooldown_sec
                    except ValueError:
                        elapsed_ok = True
                if elapsed_ok:
                    pm_res = await self.paper_miner.mine_papers(
                        limit=int(pm_cfg.get("batch_limit", 2)),
                        auto_sync=True,
                    )
                    await self.db.set_gateway_state(
                        "last_paper_mine",
                        {
                            "date": now_dt.date().isoformat(),
                            "timestamp": now_dt.isoformat(),
                            **pm_res,
                        },
                    )
                    if pm_res.get("sims_enqueued"):
                        stats["paper_ideas"] = int(pm_res["sims_enqueued"])
            except Exception:
                pass

        try:
            refilled = await self.profiler.replenish_stage1_if_low()
            if refilled:
                stats["stage1_refilled"] = refilled
        except Exception:
            pass

        queued = await self.db.claim_queued_simulations(limit=batch_limit, allowed_tracks=tracks)
        if queued:
            try:
                sub_res = await self.submitter.submit_all(queued)
            except PersonaAuthPausedError:
                await self.db.pause_active_simulations_for_auth()
                return stats

            for sim in sub_res.requeue_needed:
                await self.db.mark_simulation_failed(sim["sim_id"], "QUEUED", "Transient requeue")
                stats["requeued"] += 1

            for fail in sub_res.syntax_failures:
                stats["failed_syntax"] += 1
                await self._handle_syntax_failure(fail.simulation, fail.error_message, stats)

            by_progress: dict[str, list[dict[str, Any]]] = {}
            for handle in sub_res.submitted:
                stats["submitted"] += 1
                await self.db.mark_simulation_polling(
                    handle.simulation["sim_id"],
                    progress_url=handle.progress_url,
                    brain_sim_id=handle.brain_sim_id,
                    batch_id=handle.batch_id,
                )
                by_progress.setdefault(handle.progress_url, []).append(handle.simulation)

            if by_progress:
                await asyncio.gather(
                    *(self._poll_group(url, sims, stats) for url, sims in by_progress.items())
                )

        # Phase 2 mining funnel & portfolio gate cycle always runs to advance completions
        funnel_rep, vault_candidates = await self.funnel.run_funnel_cycle()
        stats["sign_flips"] = funnel_rep.stage1_sign_flips_enqueued
        stats["ga_children"] = funnel_rep.stage2_children_enqueued
        stats["stage3_sweeps"] = funnel_rep.stage3_sweeps_enqueued
        stats["stage3_rescues"] = funnel_rep.stage3_rescues_enqueued
        stats["critic_repairs"] = funnel_rep.stage3_critic_repairs_enqueued
        if vault_candidates:
            gate_res = await self.portfolio_gate.evaluate_and_promote(vault_candidates)
            stats["vault_promoted"] = gate_res["promoted"]
            stats["theme_held"] = gate_res.get("theme_held", 0)
            stats["decorrelated"] = gate_res["decorrelated"]
            for sim in vault_candidates:
                if sim.get("brain_alpha_id"):
                    self.telemetry.record_vault_promotion(
                        sim_id=str(sim["sim_id"]),
                        brain_alpha_id=sim.get("brain_alpha_id"),
                        track=sim["track"],
                        dual_class_flag=sim["track"],
                        sharpe=sim.get("sharpe"),
                        max_local_sc=None,
                    )

        stats["bandit_updates"] = await self.bandit.update_completed_episodes(limit=20)
        self._cycle_count += 1
        if (
            self._cycle_count == 1
            or self._cycle_count % 5 == 0
            or stats.get("user_ideas")
            or stats.get("critic_repairs")
            or stats.get("vault_promoted")
            or stats.get("theme_held")
            or stats.get("stage1_refilled")
        ):
            try:
                await self.hypothesis_sync.refresh_auto_summary()
            except Exception:
                pass
        return stats

    async def _poll_outstanding(self, stats: dict[str, int]) -> None:
        polling = await self.db.list_simulations_by_status(["POLLING"])
        if not polling:
            return
        by_url: dict[str, list[dict[str, Any]]] = {}
        for sim in polling:
            if sim.get("progress_url"):
                by_url.setdefault(sim["progress_url"], []).append(sim)
        if by_url:
            await asyncio.gather(
                *(self._poll_group(url, sims, stats) for url, sims in by_url.items())
            )

    async def _poll_group(
        self,
        progress_url: str,
        sims: list[dict[str, Any]],
        stats: dict[str, int],
    ) -> None:
        try:
            outcomes = await self.submitter.poll_simulation_or_batch(
                progress_url,
                expected_children=len(sims),
                poll_interval_sec=self.settings.brain_api.sim_poll_interval_sec,
                timeout_sec=self.settings.brain_api.sim_poll_timeout_sec,
            )
        except PersonaAuthPausedError:
            await self.db.pause_active_simulations_for_auth()
            return
        except TimeoutError as exc:
            for sim in sims:
                await self.db.mark_simulation_failed(sim["sim_id"], "QUEUED", str(exc))
                stats["requeued"] += 1
            return

        for sim, outcome in zip(sims, outcomes):
            status = str(outcome.get("status", "")).upper()
            if status in ("CANCELLED", "TIMEOUT", "RUNNING", "PENDING"):
                await self.db.mark_simulation_failed(
                    sim["sim_id"], "QUEUED", f"Batch child {status.lower()}; requeued"
                )
                stats["requeued"] += 1
                continue
            if status in ("ERROR", "FAIL", "FAILED") or not outcome.get("alpha"):
                err_msg = str(outcome.get("message") or outcome.get("detail") or outcome)
                stats["failed_syntax"] += 1
                await self._handle_syntax_failure(sim, err_msg, stats)
                continue

            alpha_id = str(outcome["alpha"])
            alpha_details = await self.submitter.fetch_alpha_details(alpha_id)
            check_payload: dict[str, Any] | None = None
            if int(sim["stage"]) == 3:
                try:
                    chk_resp = await self.auth.request_with_202_poll("GET", f"/alphas/{alpha_id}/check")
                    if chk_resp.status_code == 200 and chk_resp.content:
                        check_payload = chk_resp.json()
                except Exception:
                    check_payload = None
            metrics = extract_alpha_metrics(alpha_details, check_payload=check_payload)
            await self.db.mark_simulation_completed(sim["sim_id"], metrics)
            stats["completed"] += 1

            # Store candidate daily returns separately for Stage 2/3 & Stage 1 survival check
            try:
                records = await self.submitter.fetch_alpha_pnl(alpha_id)
                if records:
                    daily = pnl_records_to_daily_returns(records, mask_leading_flat_zeros=True)
                    region = str(sim["settings_json"]["region"])
                    self.pnl_store.upsert_returns(region, alpha_id, daily, candidate=True)
            except Exception:
                pass

        for unmatched in sims[len(outcomes) :]:
            await self.db.mark_simulation_failed(
                unmatched["sim_id"], "QUEUED", "Missing child outcome; requeued"
            )
            stats["requeued"] += 1

    async def _handle_syntax_failure(
        self,
        sim: dict[str, Any],
        error_message: str,
        stats: dict[str, int],
    ) -> None:
        sim_id = sim["sim_id"]
        if int(sim.get("attempt_count", 0)) >= self.max_repair_attempts:
            await self.db.mark_simulation_failed(sim_id, "DEAD_LETTER", error_message)
            return

        await self.db.mark_simulation_failed(sim_id, "FAILED_SYNTAX", error_message)

        # Deterministic error_memory rewrite first
        cached_rewrite = await self.error_memory.lookup_rewrite(sim["raw_expr"], error_message)
        repaired_expr: str | None = None
        if cached_rewrite and cached_rewrite != sim["raw_expr"]:
            repaired_expr = cached_rewrite
        elif self.ollama is not None:
            await self.db.mark_simulation_failed(sim_id, "REPAIRING", error_message)
            try:
                repaired_expr = await self.ollama.repair_expression(sim["raw_expr"], error_message)
            except Exception:
                repaired_expr = None

        if not repaired_expr:
            await self.db.mark_simulation_failed(sim_id, "DEAD_LETTER", error_message)
            return

        report = self.validator.validate(
            repaired_expr,
            track=sim["track"],
            stage=int(sim["stage"]),
        )
        if not report.valid:
            await self.db.mark_simulation_failed(
                sim_id, "DEAD_LETTER", "; ".join(report.errors)
            )
            return

        canon = canonicalize(repaired_expr)
        await self.error_memory.record_rewrite(sim["raw_expr"], error_message, repaired_expr)
        requeued = await self.db.requeue_repaired_simulation(
            sim_id=sim_id,
            new_expr=repaired_expr,
            canonical_abs_hash=canon.canonical_abs_hash,
            sign_bit=canon.sign_bit,
            op_count_post_wrap=report.op_count_post_wrap,
            unique_field_count_post_wrap=report.unique_field_count_post_wrap,
        )
        if requeued:
            self.telemetry.record_syntax_repair(
                sim_id=str(sim_id),
                broken_expr=sim["raw_expr"],
                error_msg=error_message,
                repaired_expr=repaired_expr,
                model=self.ollama.model if self.ollama else "error_memory",
            )
            stats["repaired"] += 1

    async def run_soak_loop(self, *, stop_event: asyncio.Event | None = None) -> None:
        while stop_event is None or not stop_event.is_set():
            try:
                res = await self.run_once()
                print(f"[worker] {res}", flush=True)
            except (asyncio.CancelledError, PersonaAuthPausedError):
                raise
            except Exception as exc:
                print(f"[worker] transient error: {exc!r}", flush=True)
                await asyncio.sleep(5.0)
            await asyncio.sleep(2.0)
