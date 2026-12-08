"""brainctl CLI: DB init, auth resume/reauth, theme sync, bootstrap, bakeoff, and worker."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.ast_engine.validator import FastExprValidator
from src.config import get_settings
from src.db.pnl_store import PnLStore, pnl_records_to_daily_returns
from src.db.postgres import Database
from src.gateway.brain_client import BrainAuthManager
from src.gateway.multi_sim import MultiSimSubmitter
from src.gateway.worker import SimulationWorker
from src.learning.bandit import BanditEngine
from src.learning.error_memory import ErrorMemoryStore
from src.learning.telemetry import TelemetryLogger
from src.llm.benchmark import run_bakeoff
from src.llm.hydrogen_batch import HydrogenBatchClient
from src.llm.ollama_client import OllamaClient
from src.mining.decorrelator import Decorrelator
from src.mining.funnel import FunnelEngine
from src.mining.hypothesis_sync import HypothesisSyncManager
from src.mining.paper_miner import PaperHypothesisMiner
from src.mining.portfolio_gate import PortfolioGate, rescore_staging_vault
from src.mining.profiler import BrainProfiler
from src.mining.theme_sync import ThemeSyncManager

app = typer.Typer(help="WorldQuant BRAIN Hybrid Alpha-Mining Pipeline CLI")
themes_app = typer.Typer(help="Power Pool theme discovery, canary verification & expiry management")
app.add_typer(themes_app, name="themes")

console = Console()


async def _open_db() -> Database:
    settings = get_settings()
    db = Database(
        settings.postgres_dsn,
        min_size=settings.min_pool_size,
        max_size=settings.max_pool_size,
    )
    await db.connect()
    return db


@app.command("init-db")
def init_db() -> None:
    """Apply sql/schema.sql to PostgreSQL 16."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        try:
            await db.init_schema(settings.project_root / "sql" / "schema.sql")
            console.print(f"[green]Schema initialized on {settings.postgres_dsn}[/green]")
        finally:
            await db.close()

    asyncio.run(_run())


@app.command("status")
def status() -> None:
    """Display simulation counts, gateway/track status, and Power Pool themes."""
    async def _run() -> None:
        db = await _open_db()
        try:
            counts = await db.get_simulation_status_counts()
            auth_state = await db.get_gateway_state("auth_status") or {"state": "RUNNING"}
            pp_state = await db.get_gateway_state("power_pool_track") or {"paused": False}
            themes = await db.list_themes()
            vault = await db.list_staging_vault()

            console.print(f"Auth State: [bold]{auth_state.get('state', 'RUNNING')}[/bold]")
            console.print(
                f"Power Pool Track: [bold]{'PAUSED' if pp_state.get('paused') else 'ACTIVE'}[/bold]"
                f" ({pp_state.get('reason', 'ok')})"
            )
            console.print(f"Simulation Counts: {counts}")
            console.print(f"Themes Tracked: {len(themes)} | Staging Vault Candidates: {len(vault)}")
        finally:
            await db.close()

    asyncio.run(_run())


@app.command("resume")
def resume() -> None:
    """Verify BRAIN session and resume AUTH_PAUSED workers/simulations."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        auth = BrainAuthManager(settings, db=db)
        try:
            ok = await auth.resume()
            console.print(f"Gateway state: {auth.state} (resumed={ok})")
        finally:
            await auth.close()
            await db.close()

    asyncio.run(_run())


@app.command("reauth")
def reauth() -> None:
    """Request fresh Persona verification URL, open browser, wait up to 600s, and auto-resume."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        auth = BrainAuthManager(settings, db=db)
        try:
            state = await auth.reauth()
            console.print(f"[green]Re-authentication finished; gateway state={state}[/green]")
        finally:
            await auth.close()
            await db.close()

    asyncio.run(_run())


@app.command("sync-fields")
def sync_fields(
    region: str = typer.Option("USA"),
    delay: int = typer.Option(1),
    universe: str = typer.Option("TOP3000"),
    limit: int = typer.Option(500),
) -> None:
    """Fetch BRAIN datasets & data fields into PostgreSQL (Phase 1 bootstrap)."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        auth = BrainAuthManager(settings, db=db)
        pnl_store = PnLStore(settings.pnl_dir)
        try:
            await auth.ensure_authenticated()
            profiler = BrainProfiler(settings, db, pnl_store, auth)
            res = await profiler.sync_fields(
                region=region, delay=delay, universe=universe, limit=limit
            )
            console.print(f"[green]Synced {res}[/green]")
        finally:
            await auth.close()
            await db.close()

    asyncio.run(_run())


@app.command("sync-alphas")
def sync_alphas(limit: int = typer.Option(200)) -> None:
    """Backfill existing active submitted BRAIN alphas and daily PnLs into Parquet/DB."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        auth = BrainAuthManager(settings, db=db)
        pnl_store = PnLStore(settings.pnl_dir)
        try:
            await auth.ensure_authenticated()
            profiler = BrainProfiler(settings, db, pnl_store, auth)
            count = await profiler.sync_active_alphas(limit=limit)
            console.print(f"[green]Synced {count} active submitted alphas.[/green]")
        finally:
            await auth.close()
            await db.close()

    asyncio.run(_run())


@app.command("seed-blueprints")
def seed_blueprints(
    max_per_blueprint: Optional[int] = typer.Option(None),
    blueprints: Optional[Path] = typer.Option(None),
) -> None:
    """Expand deterministic Phase 1 starter blueprints and enqueue simulations."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        auth = BrainAuthManager(settings, db=db)
        pnl_store = PnLStore(settings.pnl_dir)
        try:
            profiler = BrainProfiler(settings, db, pnl_store, auth)
            res = await profiler.seed_starter_blueprints_and_enqueue(
                blueprints_path=blueprints,
                max_per_blueprint=max_per_blueprint,
            )
            console.print(f"[green]Seeded blueprints & enqueued sims: {res}[/green]")
        finally:
            await auth.close()
            await db.close()

    asyncio.run(_run())


@themes_app.command("sync")
def themes_sync(
    scheduled: bool = typer.Option(False, help="Check 1st-of-month forced canary policy"),
    force_canary: bool = typer.Option(False, help="Re-verify active themes via canary sims"),
) -> None:
    """Sync Power Pool themes from BRAIN_THEMES_ENDPOINT + config/themes.yaml."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        auth = BrainAuthManager(settings, db=db)
        try:
            await auth.ensure_authenticated()
            mgr = ThemeSyncManager(settings, db, auth)
            forced = force_canary or (scheduled and await mgr.should_force_monthly_sync())
            report = await mgr.sync_themes(force_canary=forced)
            console.print(f"Theme Sync Report: {report}")
        finally:
            await auth.close()
            await db.close()

    asyncio.run(_run())


@themes_app.command("list")
def themes_list() -> None:
    """List tracked Power Pool themes and their verification/expiry statuses."""
    async def _run() -> None:
        db = await _open_db()
        try:
            rows = await db.list_themes()
            table = Table(title="Power Pool Themes")
            for col in ("theme_id", "name", "region", "delay", "universe", "multiplier", "end_date", "status"):
                table.add_column(col)
            for r in rows:
                table.add_row(
                    str(r["theme_id"]),
                    str(r["name"]),
                    str(r["region"]),
                    str(r["delay"]),
                    str(r["universe"]),
                    str(r["multiplier"]),
                    str(r.get("end_date") or "-"),
                    str(r["status"]),
                )
            console.print(table)
        finally:
            await db.close()

    asyncio.run(_run())


@app.command("vault-digest")
def vault_digest(region: Optional[str] = typer.Option(None)) -> None:
    """Print ranked candidates in Staging Vault."""
    async def _run() -> None:
        db = await _open_db()
        try:
            rows = await db.list_staging_vault(region=region)
            table = Table(title="Staging Vault Candidates")
            for col in ("brain_alpha_id", "track", "dual_class_flag", "sharpe", "max_local_sc", "ac_marginal_combo_ir"):
                table.add_column(col)
            for r in rows:
                table.add_row(
                    str(r.get("brain_alpha_id") or "-"),
                    str(r["track"]),
                    str(r["dual_class_flag"]),
                    f"{r.get('sharpe'):.2f}" if r.get("sharpe") is not None else "-",
                    f"{r.get('max_local_sc'):.3f}" if r.get("max_local_sc") is not None else "-",
                    f"{r.get('ac_marginal_combo_ir'):.3f}"
                    if r.get("ac_marginal_combo_ir") is not None
                    else "-",
                )
            console.print(table)
        finally:
            await db.close()

    asyncio.run(_run())


@app.command("mark-submitted")
def mark_submitted(
    alpha_id: str = typer.Argument(..., help="WorldQuant BRAIN Alpha ID"),
    region: str = typer.Option("USA"),
    track: str = typer.Option("REGULAR"),
    theme_id: Optional[str] = typer.Option(None),
    dual_class: Optional[str] = typer.Option(None),
) -> None:
    """Record submitted alpha, persist Parquet returns, and rescore Staging Vault."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        pnl_store = PnLStore(settings.pnl_dir)
        auth = BrainAuthManager(settings, db=db)
        try:
            cand_df = pnl_store.load_region(region, candidate=True)
            if alpha_id in cand_df.columns:
                daily = cand_df[alpha_id]
            else:
                await auth.ensure_authenticated()
                resp = await auth.request_with_202_poll("GET", f"/alphas/{alpha_id}/recordsets/pnl")
                resp.raise_for_status()
                records = resp.json().get("records", []) if resp.content else []
                daily = pnl_records_to_daily_returns(records)

            pnl_store.upsert_returns(region, alpha_id, daily, candidate=False)
            await db.mark_alpha_submitted(
                {
                    "brain_alpha_id": alpha_id,
                    "region": region,
                    "track": track,
                    "theme_id": theme_id,
                    "dual_class_flag": dual_class,
                    "is_end_date": daily.dropna().index.max().date() if not daily.dropna().empty else None,
                    "in_active_combo": track == "POWER_POOL",
                }
            )
            rescored = await rescore_staging_vault(db, pnl_store, settings, region=region)
            console.print(f"[green]Marked {alpha_id} submitted; rescored {rescored} vault candidates.[/green]")
        finally:
            await auth.close()
            await db.close()

    asyncio.run(_run())


@app.command("bakeoff")
def bakeoff(
    apply_alias: bool = typer.Option(True, help="Alias winning model as brain-local"),
) -> None:
    """Run 20-prompt FastExpr bake-off between brain-bonsai and brain-gemma."""
    async def _run() -> None:
        settings = get_settings()
        client = OllamaClient(
            base_url=settings.llm.ollama_url,
            num_ctx=settings.llm.num_ctx,
            think=settings.llm.think,
            repair_temperature=settings.llm.repair_temperature,
            mutation_temperature=settings.llm.mutation_temperature,
            timeout_sec=settings.llm.request_timeout_sec,
        )
        try:
            summaries, winner = await run_bakeoff(
                client,
                models=settings.llm.candidate_models,
                apply_alias=apply_alias,
                alias_name=settings.llm.model_alias,
            )
            table = Table(title="Ollama 20-Prompt Bake-Off")
            for col in ("Model", "Valid Syntax", "PP Compliant", "Median ms", "GPU %"):
                table.add_column(col)
            for s in summaries:
                table.add_row(
                    s.model,
                    f"{s.valid_syntax}/{s.total_prompts}",
                    f"{s.pp_compliant}/{s.total_prompts}",
                    str(s.median_latency_ms),
                    str(s.all_gpu_pct if s.all_gpu_pct is not None else "n/a"),
                )
            console.print(table)
            console.print(f"[bold green]Winner: {winner}[/bold green] (aliased={apply_alias})")
        finally:
            await client.close()

    asyncio.run(_run())


@app.command("hydrogen-batch")
def hydrogen_batch(
    max_per_blueprint: int = typer.Option(15, help="Max expanded sims per generated blueprint"),
) -> None:
    """Run the 08:00 AM daily blueprint, decorrelation & Vault rationale batch (<15k tokens)."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        validator = FastExprValidator(
            max_ops_post_wrap=settings.power_pool.max_ops_post_wrap,
            stage1_max_ops_raw=settings.power_pool.stage1_max_ops_raw,
            stage1_max_ops_with_sign_absorption=settings.power_pool.stage1_max_ops_with_sign_absorption,
            max_unique_fields=settings.power_pool.max_unique_fields,
        )
        ollama = OllamaClient(
            base_url=settings.llm.ollama_url,
            model=settings.llm.model_alias,
            num_ctx=settings.llm.num_ctx,
            think=settings.llm.think,
        )
        client = HydrogenBatchClient(settings, db, validator, ollama=ollama)
        try:
            summary = await client.generate_and_apply_daily_batch(
                max_per_blueprint=max_per_blueprint
            )
            console.print(f"[green]Hydrogen Batch Summary: {summary}[/green]")
        finally:
            await ollama.close()
            await db.close()

    asyncio.run(_run())


@app.command("sync-hypotheses")
def sync_hypotheses() -> None:
    """Ingest pending `- [ ]` ideas from hypothesis.md and refresh live findings."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        validator = FastExprValidator(
            max_ops_post_wrap=settings.power_pool.max_ops_post_wrap,
            stage1_max_ops_raw=settings.power_pool.stage1_max_ops_raw,
            stage1_max_ops_with_sign_absorption=settings.power_pool.stage1_max_ops_with_sign_absorption,
            max_unique_fields=settings.power_pool.max_unique_fields,
        )
        ollama = OllamaClient(
            base_url=settings.llm.ollama_url,
            model=settings.llm.model_alias,
            num_ctx=settings.llm.num_ctx,
            think=settings.llm.think,
        )
        syncer = HypothesisSyncManager(settings, db, validator, ollama=ollama)
        try:
            res = await syncer.sync(refresh_summary=True)
            console.print(f"[green]hypothesis.md synced: {res}[/green]")
        finally:
            await ollama.close()
            await db.close()

    asyncio.run(_run())


@app.command("mine-papers")
def mine_papers(
    query: Optional[str] = typer.Option(None, help="Optional topic keyword override"),
    limit: int = typer.Option(4, help="Max new papers to process"),
    no_sync: bool = typer.Option(False, help="Append to hypothesis.md without immediately seeding Stage 1"),
) -> None:
    """Mine arXiv q-fin & OpenAlex papers into validated FastExpr ideas in hypothesis.md."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        validator = FastExprValidator(
            max_ops_post_wrap=settings.power_pool.max_ops_post_wrap,
            stage1_max_ops_raw=settings.power_pool.stage1_max_ops_raw,
            stage1_max_ops_with_sign_absorption=settings.power_pool.stage1_max_ops_with_sign_absorption,
            max_unique_fields=settings.power_pool.max_unique_fields,
        )
        ollama = OllamaClient(
            base_url=settings.llm.ollama_url,
            model=settings.llm.model_alias,
            num_ctx=settings.llm.num_ctx,
            think=settings.llm.think,
        )
        miner = PaperHypothesisMiner(settings, db, validator, ollama)
        try:
            res = await miner.mine_papers(
                custom_query=query, limit=limit, auto_sync=not no_sync
            )
            console.print(f"[green]Paper Miner Result: {res}[/green]")
        finally:
            await ollama.close()
            await db.close()

    asyncio.run(_run())


@app.command("mine-cycle")
def mine_cycle() -> None:
    """Run one Stage 1->2->3 funnel evaluation + Portfolio Gate promotion pass."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        pnl_store = PnLStore(settings.pnl_dir)
        auth = BrainAuthManager(settings, db=db)
        validator = FastExprValidator(
            max_ops_post_wrap=settings.power_pool.max_ops_post_wrap,
            stage1_max_ops_raw=settings.power_pool.stage1_max_ops_raw,
            stage1_max_ops_with_sign_absorption=settings.power_pool.stage1_max_ops_with_sign_absorption,
            max_unique_fields=settings.power_pool.max_unique_fields,
        )
        ollama = OllamaClient(
            base_url=settings.llm.ollama_url,
            model=settings.llm.model_alias,
            num_ctx=settings.llm.num_ctx,
            think=settings.llm.think,
        )
        funnel = FunnelEngine(settings, db, pnl_store, validator, ollama=ollama)
        gate = PortfolioGate(
            settings,
            db,
            pnl_store,
            auth=auth,
            decorrelator=Decorrelator(db, validator, ollama=ollama),
        )
        try:
            await auth.ensure_authenticated()
            rep, candidates = await funnel.run_funnel_cycle()
            gate_res = await gate.evaluate_and_promote(candidates) if candidates else {"promoted": 0, "decorrelated": 0}
            console.print(f"[green]Funnel: {rep} | Vault Gate: {gate_res}[/green]")
        finally:
            await ollama.close()
            await auth.close()
            await db.close()

    asyncio.run(_run())


@app.command("bandit-status")
def bandit_status() -> None:
    """Display Discounted Factorized LinUCB state & top learned feature weights."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        pnl_store = PnLStore(settings.pnl_dir)
        bandit = BanditEngine(settings, db, pnl_store)
        try:
            import numpy as np

            for track in ("REGULAR", "POWER_POOL"):
                model = await bandit.load_model(track)
                theta = np.linalg.solve(model.a_matrix, model.b_vector)
                top = sorted(
                    zip(model.feature_names, theta.tolist()),
                    key=lambda kv: abs(kv[1]),
                    reverse=True,
                )[:10]
                console.print(
                    f"[bold]{track}[/bold]: episodes={model.episode_count}, "
                    f"features={len(model.feature_names)}, gamma={model.gamma}"
                )
                for fname, w in top:
                    console.print(f"  {fname}: {w:+.4f}")
        finally:
            await db.close()

    asyncio.run(_run())


@app.command("telemetry-stats")
def telemetry_stats() -> None:
    """Display verified LoRA telemetry event counts and Month 2+ readiness."""
    settings = get_settings()
    logger = TelemetryLogger(settings.telemetry_dir)
    console.print(logger.get_stats())


@app.command("run-worker")
def run_worker(
    once: bool = typer.Option(False, help="Run a single worker cycle and exit"),
    batch_limit: int = typer.Option(20),
) -> None:
    """Start the simulation worker loop (use scripts/run_soak.sh for caffeinate -is)."""
    async def _run() -> None:
        settings = get_settings()
        db = await _open_db()
        pnl_store = PnLStore(settings.pnl_dir)
        auth = BrainAuthManager(settings, db=db)
        submitter = MultiSimSubmitter(auth, max_batch_size=settings.brain_api.max_batch_size)
        validator = FastExprValidator(
            max_ops_post_wrap=settings.power_pool.max_ops_post_wrap,
            stage1_max_ops_raw=settings.power_pool.stage1_max_ops_raw,
            stage1_max_ops_with_sign_absorption=settings.power_pool.stage1_max_ops_with_sign_absorption,
            max_unique_fields=settings.power_pool.max_unique_fields,
        )
        err_mem = ErrorMemoryStore(db)
        ollama = OllamaClient(
            base_url=settings.llm.ollama_url,
            model=settings.llm.model_alias,
            num_ctx=settings.llm.num_ctx,
            think=settings.llm.think,
            repair_temperature=settings.llm.repair_temperature,
            mutation_temperature=settings.llm.mutation_temperature,
        )
        worker = SimulationWorker(
            settings=settings,
            db=db,
            pnl_store=pnl_store,
            auth=auth,
            submitter=submitter,
            validator=validator,
            error_memory=err_mem,
            ollama=ollama,
        )
        try:
            await auth.ensure_authenticated()
            if once:
                res = await worker.run_once(batch_limit=batch_limit)
                console.print(f"Worker cycle: {res}")
            else:
                await worker.run_soak_loop()
        finally:
            await ollama.close()
            await auth.close()
            await db.close()

    asyncio.run(_run())


def main() -> None:
    app()


if __name__ == "__main__":
    main()
