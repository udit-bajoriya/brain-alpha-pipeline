"""Async PostgreSQL 16 pool and ledger CRUD."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import asyncpg


class Database:
    """Asyncpg connection pool and domain repository."""

    def __init__(self, dsn: str, min_size: int = 2, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool: asyncpg.Pool | None = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database pool is not connected. Call connect() first.")
        return self._pool

    async def connect(self) -> None:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                dsn=self._dsn,
                min_size=self._min_size,
                max_size=self._max_size,
            )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def init_schema(self, schema_path: Path) -> None:
        sql = schema_path.read_text(encoding="utf-8")
        async with self.pool.acquire() as conn:
            await conn.execute(sql)

    # ------------------------------------------------------------------
    # Datasets & Data Fields
    # ------------------------------------------------------------------

    async def upsert_datasets(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        query = """
            INSERT INTO datasets (
                dataset_id, region, delay, universe, name, category,
                coverage, alpha_count, user_count, dataset_pc_pass_rate,
                is_deprecated, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, NOW())
            ON CONFLICT (dataset_id, region, delay, universe) DO UPDATE SET
                name = COALESCE(EXCLUDED.name, datasets.name),
                category = COALESCE(EXCLUDED.category, datasets.category),
                coverage = COALESCE(EXCLUDED.coverage, datasets.coverage),
                alpha_count = COALESCE(EXCLUDED.alpha_count, datasets.alpha_count),
                user_count = COALESCE(EXCLUDED.user_count, datasets.user_count),
                dataset_pc_pass_rate = COALESCE(
                    EXCLUDED.dataset_pc_pass_rate, datasets.dataset_pc_pass_rate
                ),
                is_deprecated = EXCLUDED.is_deprecated,
                updated_at = NOW()
        """
        args = [
            (
                r["dataset_id"],
                r["region"],
                int(r["delay"]),
                r["universe"],
                r.get("name"),
                r.get("category"),
                r.get("coverage"),
                r.get("alpha_count", 0),
                r.get("user_count", 0),
                r.get("dataset_pc_pass_rate"),
                bool(r.get("is_deprecated", False)),
            )
            for r in rows
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(query, args)
        return len(args)

    async def upsert_data_fields(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        query = """
            INSERT INTO data_fields (
                field_id, dataset_id, region, delay, universe, field_type,
                description, coverage, alpha_count, user_count, is_deprecated, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, NOW())
            ON CONFLICT (field_id, region, delay, universe) DO UPDATE SET
                dataset_id = EXCLUDED.dataset_id,
                field_type = EXCLUDED.field_type,
                description = COALESCE(EXCLUDED.description, data_fields.description),
                coverage = COALESCE(EXCLUDED.coverage, data_fields.coverage),
                alpha_count = COALESCE(EXCLUDED.alpha_count, data_fields.alpha_count),
                user_count = COALESCE(EXCLUDED.user_count, data_fields.user_count),
                is_deprecated = EXCLUDED.is_deprecated,
                updated_at = NOW()
        """
        args = [
            (
                r["field_id"],
                r["dataset_id"],
                r["region"],
                int(r["delay"]),
                r["universe"],
                r["field_type"],
                r.get("description"),
                r.get("coverage"),
                r.get("alpha_count", 0),
                r.get("user_count", 0),
                bool(r.get("is_deprecated", False)),
            )
            for r in rows
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(query, args)
        return len(args)

    async def query_fields(
        self,
        region: str,
        delay: int,
        universe: str,
        field_types: list[str] | None = None,
        dataset_ids: list[str] | None = None,
        field_ids: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = ["region = $1", "delay = $2", "universe = $3", "NOT is_deprecated"]
        params: list[Any] = [region, int(delay), universe]
        idx = 4
        if field_types:
            clauses.append(f"field_type = ANY(${idx}::text[])")
            params.append(field_types)
            idx += 1
        if dataset_ids:
            clauses.append(f"dataset_id = ANY(${idx}::text[])")
            params.append(dataset_ids)
            idx += 1
        if field_ids:
            clauses.append(f"field_id = ANY(${idx}::text[])")
            params.append(field_ids)
            idx += 1
        params.append(limit)
        sql = f"""
            SELECT field_id, dataset_id, region, delay, universe, field_type, coverage
            FROM data_fields
            WHERE {' AND '.join(clauses)}
            ORDER BY COALESCE(coverage, 0) DESC, user_count DESC, field_id ASC
            LIMIT ${idx}
        """
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(sql, *params)
        return [dict(r) for r in recs]

    async def get_used_field_counts(self, region: str, delay: int) -> dict[str, int]:
        """Count how many times each identifier appears in recent simulations for (region, delay)."""
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT raw_expr
                FROM simulations
                WHERE settings_json->>'region' = $1
                  AND COALESCE((settings_json->>'delay')::int, 1) = $2
                ORDER BY created_at DESC
                LIMIT 1000
                """,
                region,
                int(delay),
            )
        counts: dict[str, int] = {}
        ident_re = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")
        for rec in recs:
            for tok in set(ident_re.findall(str(rec["raw_expr"]))):
                counts[tok] = counts.get(tok, 0) + 1
        return counts

    # ------------------------------------------------------------------
    # Power Pool Themes (Item 5)
    # ------------------------------------------------------------------

    async def upsert_theme(self, theme: dict[str, Any]) -> None:
        query = """
            INSERT INTO powerpool_themes (
                theme_id, name, region, delay, universe, eligible_datasets,
                required_neutralization, start_date, end_date, multiplier,
                status, last_verified_at, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, $10, $11, $12, NOW())
            ON CONFLICT (theme_id) DO UPDATE SET
                name = EXCLUDED.name,
                region = EXCLUDED.region,
                delay = EXCLUDED.delay,
                universe = EXCLUDED.universe,
                eligible_datasets = EXCLUDED.eligible_datasets,
                required_neutralization = EXCLUDED.required_neutralization,
                start_date = EXCLUDED.start_date,
                end_date = EXCLUDED.end_date,
                multiplier = EXCLUDED.multiplier,
                status = CASE
                    WHEN powerpool_themes.status = 'VERIFIED_ACTIVE'
                         AND EXCLUDED.status = 'DISCOVERED'
                    THEN 'VERIFIED_ACTIVE'
                    ELSE EXCLUDED.status
                END,
                last_verified_at = COALESCE(
                    EXCLUDED.last_verified_at, powerpool_themes.last_verified_at
                ),
                updated_at = NOW()
        """
        async with self.pool.acquire() as conn:
            await conn.execute(
                query,
                theme["theme_id"],
                theme["name"],
                theme["region"],
                int(theme["delay"]),
                theme["universe"],
                json.dumps(theme.get("eligible_datasets", [])),
                theme.get("required_neutralization"),
                theme.get("start_date"),
                theme.get("end_date"),
                float(theme.get("multiplier", 1.0)),
                theme["status"],
                theme.get("last_verified_at"),
            )

    async def update_theme_status(
        self,
        theme_id: str,
        status: str,
        multiplier: float | None = None,
        last_verified_at: datetime | None = None,
    ) -> None:
        query = """
            UPDATE powerpool_themes
            SET status = $2,
                multiplier = COALESCE($3, multiplier),
                last_verified_at = COALESCE($4, last_verified_at),
                updated_at = NOW()
            WHERE theme_id = $1
        """
        async with self.pool.acquire() as conn:
            await conn.execute(query, theme_id, status, multiplier, last_verified_at)

    async def apply_theme_expiry_guards(self, expiring_hours: int = 48) -> dict[str, int]:
        today = date.today()
        soon_cutoff = (datetime.now(timezone.utc) + timedelta(hours=expiring_hours)).date()
        async with self.pool.acquire() as conn:
            expired = await conn.fetch(
                """
                UPDATE powerpool_themes
                SET status = 'EXPIRED', updated_at = NOW()
                WHERE end_date IS NOT NULL
                  AND end_date < $1
                  AND status <> 'EXPIRED'
                RETURNING theme_id
                """,
                today,
            )
            expiring = await conn.fetch(
                """
                UPDATE powerpool_themes
                SET status = 'EXPIRING_SOON', updated_at = NOW()
                WHERE end_date IS NOT NULL
                  AND end_date >= $1
                  AND end_date <= $2
                  AND status IN ('DISCOVERED', 'VERIFIED_ACTIVE')
                RETURNING theme_id
                """,
                today,
                soon_cutoff,
            )
        return {"expired": len(expired), "expiring_soon": len(expiring)}

    async def list_themes(self, statuses: list[str] | None = None) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            if statuses:
                recs = await conn.fetch(
                    """
                    SELECT * FROM powerpool_themes
                    WHERE status = ANY($1::text[])
                    ORDER BY end_date ASC NULLS LAST, theme_id ASC
                    """,
                    statuses,
                )
            else:
                recs = await conn.fetch(
                    "SELECT * FROM powerpool_themes ORDER BY end_date ASC NULLS LAST, theme_id ASC"
                )
        results: list[dict[str, Any]] = []
        for r in recs:
            row = dict(r)
            if isinstance(row.get("eligible_datasets"), str):
                row["eligible_datasets"] = json.loads(row["eligible_datasets"])
            results.append(row)
        return results

    # ------------------------------------------------------------------
    # Blueprints & Simulations Ledger
    # ------------------------------------------------------------------

    async def insert_blueprint(self, bp: dict[str, Any]) -> UUID:
        query = """
            INSERT INTO blueprints (
                track, template_family, template_expr, hypothesis,
                region, universe, delay, dataset_ids, theme_id
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)
            RETURNING blueprint_id
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                bp["track"],
                bp["template_family"],
                bp["template_expr"],
                bp["hypothesis"],
                bp["region"],
                bp.get("universe", "TOP3000"),
                int(bp.get("delay", 1)),
                json.dumps(bp.get("dataset_ids", [])),
                bp.get("theme_id"),
            )
        assert row is not None
        return row["blueprint_id"]

    async def list_blueprints(self, track: str | None = None) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            if track:
                recs = await conn.fetch(
                    "SELECT * FROM blueprints WHERE track = $1 ORDER BY created_at DESC",
                    track,
                )
            else:
                recs = await conn.fetch("SELECT * FROM blueprints ORDER BY created_at DESC")
        out = []
        for r in recs:
            d = dict(r)
            if isinstance(d.get("dataset_ids"), str):
                d["dataset_ids"] = json.loads(d["dataset_ids"])
            out.append(d)
        return out

    async def list_blueprints_with_stats(self, limit: int = 50) -> list[dict[str, Any]]:
        query = """
            SELECT b.blueprint_id, b.track, b.template_family, b.template_expr,
                   b.hypothesis, b.region, b.universe, b.delay, b.dataset_ids,
                   b.created_at,
                   COUNT(s.sim_id)::int AS total_sims,
                   COUNT(s.sim_id) FILTER (WHERE s.status = 'COMPLETED')::int AS completed_sims,
                   MAX(s.sharpe) FILTER (WHERE s.status = 'COMPLETED') AS best_sharpe
            FROM blueprints b
            LEFT JOIN simulations s ON s.blueprint_id = b.blueprint_id
            GROUP BY b.blueprint_id
            ORDER BY MAX(s.sharpe) DESC NULLS LAST, b.created_at DESC
            LIMIT $1
        """
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(query, limit)
        out: list[dict[str, Any]] = []
        for r in recs:
            d = dict(r)
            if isinstance(d.get("dataset_ids"), str):
                d["dataset_ids"] = json.loads(d["dataset_ids"])
            out.append(d)
        return out

    async def list_recent_critic_episodes(self, limit: int = 10) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT track, region, failure_signature, strategy_tag, diagnosis,
                       parent_expr, child_expr, parent_sharpe, child_sharpe,
                       parent_fitness, child_fitness, parent_turnover, child_turnover,
                       reward, resolved, created_at
                FROM critic_episodes
                ORDER BY created_at DESC
                LIMIT $1
                """,
                limit,
            )
        return [dict(r) for r in recs]

    async def enqueue_simulation(self, sim: dict[str, Any]) -> UUID | None:
        query = """
            INSERT INTO simulations (
                blueprint_id, parent_sim_id, track, stage, theme_id,
                raw_expr, canonical_abs_hash, sign_bit, settings_hash, settings_json,
                op_count_post_wrap, unique_field_count_post_wrap,
                ga_generation, is_sign_flip_child, decorrelation_parent_id,
                rescue_depth, rescue_reason, status
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11, $12, $13, $14, $15, $16, $17, 'QUEUED')
            ON CONFLICT (canonical_abs_hash, sign_bit, settings_hash)
            WHERE status NOT IN ('FAILED_SYNTAX', 'DEAD_LETTER')
            DO NOTHING
            RETURNING sim_id
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                sim.get("blueprint_id"),
                sim.get("parent_sim_id"),
                sim["track"],
                int(sim.get("stage", 1)),
                sim.get("theme_id"),
                sim["raw_expr"],
                sim["canonical_abs_hash"],
                int(sim["sign_bit"]),
                sim["settings_hash"],
                json.dumps(sim["settings_json"]),
                int(sim["op_count_post_wrap"]),
                int(sim["unique_field_count_post_wrap"]),
                int(sim.get("ga_generation", 0)),
                bool(sim.get("is_sign_flip_child", False)),
                sim.get("decorrelation_parent_id"),
                int(sim.get("rescue_depth", 0)),
                sim.get("rescue_reason"),
            )
        return row["sim_id"] if row else None

    async def count_queued_simulations(
        self, *, stage: int | None = None, track: str | None = None
    ) -> int:
        conds = ["status = 'QUEUED'"]
        params: list[Any] = []
        if stage is not None:
            params.append(int(stage))
            conds.append(f"stage = ${len(params)}")
        if track is not None:
            params.append(track)
            conds.append(f"track = ${len(params)}")
        sql = f"SELECT COUNT(*) AS cnt FROM simulations WHERE {' AND '.join(conds)}"
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(sql, *params)
        return int(row["cnt"]) if row else 0

    async def claim_queued_simulations(
        self, limit: int, allowed_tracks: list[str] | None = None
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        tracks = allowed_tracks or ["REGULAR", "POWER_POOL"]
        s1_reserve = max(1, (limit * 20) // 100) if limit >= 3 else 0
        s3_cap = max(1, (limit * 30) // 100) if limit >= 3 else 1
        s2_cap = (
            max(1, min((limit * 30) // 100, max(0, limit - s1_reserve - s3_cap)))
            if limit >= 3
            else 1
        )

        claim_stage_sql = """
            WITH ranked AS (
                SELECT sim_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY CASE
                               WHEN $3 = 1 THEN COALESCE(blueprint_id::text, canonical_abs_hash)
                               ELSE canonical_abs_hash
                           END
                           ORDER BY CASE WHEN track = 'POWER_POOL' THEN 0 ELSE 1 END, created_at ASC
                       ) AS rr_rn,
                       CASE WHEN track = 'POWER_POOL' THEN 0 ELSE 1 END AS track_prio,
                       created_at
                FROM simulations
                WHERE status = 'QUEUED'
                  AND track = ANY($2::text[])
                  AND stage = $3
            ),
            picked AS (
                SELECT s.sim_id
                FROM simulations s
                JOIN ranked r ON r.sim_id = s.sim_id
                WHERE s.status = 'QUEUED'
                ORDER BY r.rr_rn ASC, r.track_prio ASC, r.created_at ASC
                LIMIT $1
                FOR UPDATE OF s SKIP LOCKED
            )
            UPDATE simulations s
            SET status = 'IN_FLIGHT',
                attempt_count = s.attempt_count + 1,
                updated_at = NOW()
            FROM picked
            WHERE s.sim_id = picked.sim_id
            RETURNING s.*
        """
        backfill_sql = """
            WITH picked AS (
                SELECT sim_id
                FROM simulations
                WHERE status = 'QUEUED'
                  AND track = ANY($2::text[])
                ORDER BY stage DESC, CASE WHEN track = 'POWER_POOL' THEN 0 ELSE 1 END, created_at ASC
                LIMIT $1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE simulations s
            SET status = 'IN_FLIGHT',
                attempt_count = s.attempt_count + 1,
                updated_at = NOW()
            FROM picked
            WHERE s.sim_id = picked.sim_id
            RETURNING s.*
        """
        claimed: list[Any] = []
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                if s1_reserve > 0:
                    recs = await conn.fetch(claim_stage_sql, s1_reserve, tracks, 1)
                    claimed.extend(recs)

                for stg, cap in ((3, s3_cap), (2, s2_cap)):
                    rem = limit - len(claimed)
                    if rem <= 0:
                        break
                    recs = await conn.fetch(claim_stage_sql, min(cap, rem), tracks, stg)
                    claimed.extend(recs)

                rem = limit - len(claimed)
                if rem > 0:
                    recs = await conn.fetch(claim_stage_sql, rem, tracks, 1)
                    claimed.extend(recs)

                rem = limit - len(claimed)
                if rem > 0:
                    recs = await conn.fetch(backfill_sql, rem, tracks)
                    claimed.extend(recs)
        return [self._decode_sim_row(r) for r in claimed]

    async def list_simulations_by_status(self, statuses: list[str]) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                "SELECT * FROM simulations WHERE status = ANY($1::text[]) ORDER BY created_at ASC",
                statuses,
            )
        return [self._decode_sim_row(r) for r in recs]

    async def mark_simulation_polling(
        self,
        sim_id: UUID,
        progress_url: str,
        brain_sim_id: str | None = None,
        batch_id: str | None = None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE simulations
                SET status = 'POLLING',
                    progress_url = $2,
                    brain_sim_id = COALESCE($3, brain_sim_id),
                    batch_id = COALESCE($4, batch_id),
                    updated_at = NOW()
                WHERE sim_id = $1
                """,
                sim_id,
                progress_url,
                brain_sim_id,
                batch_id,
            )

    async def mark_simulation_completed(
        self, sim_id: UUID, metrics: dict[str, Any]
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE simulations
                SET status = 'COMPLETED',
                    brain_alpha_id = $2,
                    sharpe = $3,
                    fitness = $4,
                    turnover = $5,
                    returns = $6,
                    drawdown = $7,
                    margin = $8,
                    two_year_sharpe = $9,
                    sub_universe_sharpe = $10,
                    investability_sharpe = $11,
                    is_checks_json = $12::jsonb,
                    themes_json = $13::jsonb,
                    last_error = NULL,
                    updated_at = NOW()
                WHERE sim_id = $1
                """,
                sim_id,
                metrics.get("brain_alpha_id"),
                metrics.get("sharpe"),
                metrics.get("fitness"),
                metrics.get("turnover"),
                metrics.get("returns"),
                metrics.get("drawdown"),
                metrics.get("margin"),
                metrics.get("two_year_sharpe"),
                metrics.get("sub_universe_sharpe"),
                metrics.get("investability_sharpe"),
                json.dumps(metrics.get("is_checks_json"))
                if metrics.get("is_checks_json") is not None
                else None,
                json.dumps(metrics.get("themes_json"))
                if metrics.get("themes_json") is not None
                else None,
            )

    async def mark_simulation_failed(
        self, sim_id: UUID, status: str, error_text: str
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE simulations
                SET status = $2,
                    last_error = $3,
                    updated_at = NOW()
                WHERE sim_id = $1
                """,
                sim_id,
                status,
                error_text[:2000],
            )

    async def requeue_repaired_simulation(
        self,
        sim_id: UUID,
        new_expr: str,
        canonical_abs_hash: str,
        sign_bit: int,
        op_count_post_wrap: int,
        unique_field_count_post_wrap: int,
    ) -> bool:
        async with self.pool.acquire() as conn:
            try:
                await conn.execute(
                    """
                    UPDATE simulations
                    SET raw_expr = $2,
                        canonical_abs_hash = $3,
                        sign_bit = $4,
                        op_count_post_wrap = $5,
                        unique_field_count_post_wrap = $6,
                        status = 'QUEUED',
                        progress_url = NULL,
                        brain_sim_id = NULL,
                        updated_at = NOW()
                    WHERE sim_id = $1
                    """,
                    sim_id,
                    new_expr,
                    canonical_abs_hash,
                    sign_bit,
                    op_count_post_wrap,
                    unique_field_count_post_wrap,
                )
                return True
            except asyncpg.UniqueViolationError:
                await conn.execute(
                    """
                    UPDATE simulations
                    SET status = 'DEAD_LETTER',
                        last_error = 'Duplicate expression after syntax repair',
                        updated_at = NOW()
                    WHERE sim_id = $1
                    """,
                    sim_id,
                )
                return False

    async def pause_active_simulations_for_auth(self) -> int:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                UPDATE simulations
                SET status = 'AUTH_PAUSED', updated_at = NOW()
                WHERE status IN ('IN_FLIGHT', 'POLLING')
                RETURNING sim_id
                """
            )
        return len(rows)

    async def resume_auth_paused_simulations(self) -> int:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                UPDATE simulations
                SET status = CASE
                    WHEN progress_url IS NOT NULL THEN 'POLLING'
                    ELSE 'QUEUED'
                END,
                updated_at = NOW()
                WHERE status = 'AUTH_PAUSED'
                RETURNING sim_id
                """
            )
        return len(rows)

    async def get_simulation_status_counts(self) -> dict[str, int]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT status, COUNT(*)::int AS cnt FROM simulations GROUP BY status"
            )
        return {r["status"]: r["cnt"] for r in rows}

    # ------------------------------------------------------------------
    # Submitted Alphas & Staging Vault
    # ------------------------------------------------------------------

    async def upsert_submitted_alpha(self, alpha: dict[str, Any]) -> None:
        query = """
            INSERT INTO submitted_alphas (
                brain_alpha_id, region, track, theme_id, dual_class_flag,
                is_end_date, in_sc_pool, in_active_combo, submitted_at,
                os_sharpe, os_decay_ratio
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, COALESCE($9, NOW()), $10, $11)
            ON CONFLICT (brain_alpha_id) DO UPDATE SET
                region = EXCLUDED.region,
                track = EXCLUDED.track,
                theme_id = COALESCE(EXCLUDED.theme_id, submitted_alphas.theme_id),
                dual_class_flag = COALESCE(EXCLUDED.dual_class_flag, submitted_alphas.dual_class_flag),
                is_end_date = COALESCE(EXCLUDED.is_end_date, submitted_alphas.is_end_date),
                in_sc_pool = submitted_alphas.in_sc_pool OR EXCLUDED.in_sc_pool,
                in_active_combo = EXCLUDED.in_active_combo,
                os_sharpe = COALESCE(EXCLUDED.os_sharpe, submitted_alphas.os_sharpe),
                os_decay_ratio = COALESCE(EXCLUDED.os_decay_ratio, submitted_alphas.os_decay_ratio)
        """
        async with self.pool.acquire() as conn:
            await conn.execute(
                query,
                alpha["brain_alpha_id"],
                alpha["region"],
                alpha.get("track", "REGULAR"),
                alpha.get("theme_id"),
                alpha.get("dual_class_flag"),
                alpha.get("is_end_date"),
                bool(alpha.get("in_sc_pool", True)),
                bool(alpha.get("in_active_combo", False)),
                alpha.get("submitted_at"),
                alpha.get("os_sharpe"),
                alpha.get("os_decay_ratio"),
            )

    async def list_submitted_alphas(
        self,
        region: str | None = None,
        in_sc_pool: bool | None = None,
        in_active_combo: bool | None = None,
        theme_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        idx = 1
        if region is not None:
            clauses.append(f"region = ${idx}")
            params.append(region)
            idx += 1
        if in_sc_pool is not None:
            clauses.append(f"in_sc_pool = ${idx}")
            params.append(in_sc_pool)
            idx += 1
        if in_active_combo is not None:
            clauses.append(f"in_active_combo = ${idx}")
            params.append(in_active_combo)
            idx += 1
        if theme_id is not None:
            clauses.append(f"theme_id = ${idx}")
            params.append(theme_id)
            idx += 1
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                f"SELECT * FROM submitted_alphas {where} ORDER BY submitted_at DESC",
                *params,
            )
        return [dict(r) for r in recs]

    async def mark_alpha_submitted(self, alpha: dict[str, Any]) -> None:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    INSERT INTO submitted_alphas (
                        brain_alpha_id, region, track, theme_id, dual_class_flag,
                        is_end_date, in_sc_pool, in_active_combo, submitted_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, TRUE, $7, NOW())
                    ON CONFLICT (brain_alpha_id) DO UPDATE SET
                        in_sc_pool = TRUE,
                        in_active_combo = EXCLUDED.in_active_combo,
                        theme_id = COALESCE(EXCLUDED.theme_id, submitted_alphas.theme_id),
                        dual_class_flag = COALESCE(
                            EXCLUDED.dual_class_flag, submitted_alphas.dual_class_flag
                        ),
                        is_end_date = COALESCE(EXCLUDED.is_end_date, submitted_alphas.is_end_date)
                    """,
                    alpha["brain_alpha_id"],
                    alpha["region"],
                    alpha["track"],
                    alpha.get("theme_id"),
                    alpha.get("dual_class_flag"),
                    alpha.get("is_end_date"),
                    bool(alpha.get("in_active_combo", alpha["track"] == "POWER_POOL")),
                )
                await conn.execute(
                    """
                    UPDATE staging_vault
                    SET status = 'SUBMITTED', last_rescored_at = NOW()
                    WHERE brain_alpha_id = $1 AND status IN ('CANDIDATE', 'THEME_HOLD')
                    """,
                    alpha["brain_alpha_id"],
                )
                if alpha.get("dual_class_flag") == "PURE_PP" and alpha.get("theme_id"):
                    await conn.execute(
                        """
                        UPDATE powerpool_themes
                        SET monthly_pure_quota_used = monthly_pure_quota_used + 1,
                            updated_at = NOW()
                        WHERE theme_id = $1
                        """,
                        alpha["theme_id"],
                    )

    async def list_staging_vault(
        self, region: str | None = None, status: str = "CANDIDATE"
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            if region:
                recs = await conn.fetch(
                    """
                    SELECT v.*, s.raw_expr, s.sharpe, s.fitness, s.turnover,
                           (s.settings_json->>'region') AS region
                    FROM staging_vault v
                    JOIN simulations s ON s.sim_id = v.sim_id
                    WHERE v.status = $1 AND (s.settings_json->>'region') = $2
                    ORDER BY v.vault_rank ASC NULLS LAST, v.created_at DESC
                    """,
                    status,
                    region,
                )
            else:
                recs = await conn.fetch(
                    """
                    SELECT v.*, s.raw_expr, s.sharpe, s.fitness, s.turnover,
                           (s.settings_json->>'region') AS region
                    FROM staging_vault v
                    JOIN simulations s ON s.sim_id = v.sim_id
                    WHERE v.status = $1
                    ORDER BY v.vault_rank ASC NULLS LAST, v.created_at DESC
                    """,
                    status,
                )
        return [dict(r) for r in recs]

    async def update_vault_scores(
        self,
        vault_id: UUID,
        max_local_sc: float | None,
        ac_marginal_combo_ir: float | None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE staging_vault
                SET max_local_sc = $2,
                    ac_marginal_combo_ir = $3,
                    last_rescored_at = NOW()
                WHERE vault_id = $1
                """,
                vault_id,
                max_local_sc,
                ac_marginal_combo_ir,
            )

    # ------------------------------------------------------------------
    # Phase 2 Funnel, Decorrelation & Vault Management
    # ------------------------------------------------------------------

    async def get_unprocessed_completed_simulations(
        self, stage: int, limit: int = 100
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT * FROM simulations
                WHERE status = 'COMPLETED'
                  AND stage = $1
                  AND NOT funnel_processed
                ORDER BY updated_at ASC
                LIMIT $2
                """,
                int(stage),
                limit,
            )
        return [self._decode_sim_row(r) for r in recs]

    async def mark_funnel_processed(
        self,
        sim_id: UUID,
        *,
        dsr_prob: float | None = None,
        yearly_stats_json: dict[str, Any] | None = None,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE simulations
                SET funnel_processed = TRUE,
                    dsr_prob = COALESCE($2, dsr_prob),
                    yearly_stats_json = COALESCE($3::jsonb, yearly_stats_json),
                    updated_at = NOW()
                WHERE sim_id = $1
                """,
                sim_id,
                dsr_prob,
                json.dumps(yearly_stats_json) if yearly_stats_json is not None else None,
            )

    async def get_stage_survivors(
        self,
        stages: list[int],
        *,
        track: str,
        min_sharpe: float = 0.60,
        max_turnover: float = 0.85,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT s.*, b.template_family
                FROM simulations s
                LEFT JOIN blueprints b ON b.blueprint_id = s.blueprint_id
                WHERE s.status = 'COMPLETED'
                  AND s.track = $1
                  AND s.stage = ANY($2::int[])
                  AND COALESCE(s.sharpe, -999) >= $3
                  AND COALESCE(s.turnover, 999) <= $4
                ORDER BY s.sharpe DESC, s.fitness DESC NULLS LAST
                LIMIT $5
                """,
                track,
                stages,
                min_sharpe,
                max_turnover,
                limit,
            )
        return [self._decode_sim_row(r) for r in recs]

    async def get_stage3_family_members(self, parent_sim_id: UUID) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT * FROM simulations
                WHERE stage = 3
                  AND (parent_sim_id = $1 OR sim_id = $1)
                  AND status = 'COMPLETED'
                ORDER BY sharpe DESC NULLS LAST
                """,
                parent_sim_id,
            )
        return [self._decode_sim_row(r) for r in recs]

    async def count_distinct_trials(
        self, track: str, blueprint_id: UUID | None = None
    ) -> int:
        async with self.pool.acquire() as conn:
            if blueprint_id is not None:
                val = await conn.fetchval(
                    """
                    SELECT COUNT(DISTINCT canonical_abs_hash)::int
                    FROM simulations
                    WHERE track = $1 AND blueprint_id = $2
                    """,
                    track,
                    blueprint_id,
                )
            else:
                val = await conn.fetchval(
                    "SELECT COUNT(DISTINCT canonical_abs_hash)::int FROM simulations WHERE track = $1",
                    track,
                )
        return int(val or 0)

    async def get_trial_sharpes(self, track: str, limit: int = 500) -> list[float]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT sharpe FROM simulations
                WHERE track = $1 AND status = 'COMPLETED' AND sharpe IS NOT NULL
                ORDER BY updated_at DESC
                LIMIT $2
                """,
                track,
                limit,
            )
        return [float(r["sharpe"]) for r in rows]

    async def get_near_miss_simulations(
        self, *, min_sharpe: float = 0.80, limit: int = 30
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT s.*
                FROM simulations s
                LEFT JOIN staging_vault v ON v.sim_id = s.sim_id
                WHERE s.status = 'COMPLETED'
                  AND COALESCE(s.sharpe, 0) >= $1
                  AND v.sim_id IS NULL
                  AND s.decorrelation_parent_id IS NULL
                ORDER BY s.sharpe DESC
                LIMIT $2
                """,
                min_sharpe,
                limit,
            )
        return [self._decode_sim_row(r) for r in recs]

    async def upsert_staging_vault(self, entry: dict[str, Any]) -> UUID:
        query = """
            INSERT INTO staging_vault (
                sim_id, brain_alpha_id, track, theme_id, dual_class_flag,
                max_local_sc, pc_score, ac_marginal_combo_ir, rationale_text,
                vault_rank, status, last_rescored_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, NOW())
            ON CONFLICT (sim_id) DO UPDATE SET
                brain_alpha_id = COALESCE(EXCLUDED.brain_alpha_id, staging_vault.brain_alpha_id),
                dual_class_flag = EXCLUDED.dual_class_flag,
                max_local_sc = EXCLUDED.max_local_sc,
                pc_score = COALESCE(EXCLUDED.pc_score, staging_vault.pc_score),
                ac_marginal_combo_ir = COALESCE(
                    EXCLUDED.ac_marginal_combo_ir, staging_vault.ac_marginal_combo_ir
                ),
                rationale_text = COALESCE(EXCLUDED.rationale_text, staging_vault.rationale_text),
                status = CASE
                    WHEN staging_vault.status = 'SUBMITTED' THEN 'SUBMITTED'
                    ELSE EXCLUDED.status
                END,
                last_rescored_at = NOW()
            RETURNING vault_id
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                entry["sim_id"],
                entry.get("brain_alpha_id"),
                entry["track"],
                entry.get("theme_id"),
                entry["dual_class_flag"],
                entry.get("max_local_sc"),
                entry.get("pc_score"),
                entry.get("ac_marginal_combo_ir"),
                entry.get("rationale_text"),
                entry.get("vault_rank"),
                entry.get("status", "CANDIDATE"),
            )
        assert row is not None
        return row["vault_id"]

    async def update_vault_rationale(self, sim_id: UUID, rationale_text: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE staging_vault
                SET rationale_text = $2, last_rescored_at = NOW()
                WHERE sim_id = $1
                """,
                sim_id,
                rationale_text,
            )

    async def rerank_staging_vault(self) -> int:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                WITH ranked AS (
                    SELECT v.vault_id,
                           ROW_NUMBER() OVER (
                               ORDER BY
                                   COALESCE(v.ac_marginal_combo_ir, 0) DESC,
                                   COALESCE(s.fitness, 0) DESC,
                                   COALESCE(s.sharpe, 0) DESC
                           ) AS rn
                    FROM staging_vault v
                    JOIN simulations s ON s.sim_id = v.sim_id
                    WHERE v.status = 'CANDIDATE'
                )
                UPDATE staging_vault sv
                SET vault_rank = ranked.rn
                FROM ranked
                WHERE sv.vault_id = ranked.vault_id
                RETURNING sv.vault_id
                """
            )
        return len(rows)

    async def list_dataset_user_counts(self, region: str) -> dict[str, int]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT dataset_id, COALESCE(user_count, 999999) AS uc FROM datasets WHERE region = $1",
                region,
            )
        return {r["dataset_id"]: int(r["uc"]) for r in rows}

    # ------------------------------------------------------------------
    # Error Memory & Gateway State
    # ------------------------------------------------------------------

    async def lookup_error_rewrite(
        self, operator: str, field_type: str, error_signature: str
    ) -> str | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT rewrite_rule
                FROM error_memory
                WHERE operator = $1 AND field_type = $2 AND error_signature = $3
                """,
                operator,
                field_type,
                error_signature,
            )
        return row["rewrite_rule"] if row else None

    async def record_error_rewrite(
        self, operator: str, field_type: str, error_signature: str, rewrite_rule: str
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO error_memory (operator, field_type, error_signature, rewrite_rule, hit_count)
                VALUES ($1, $2, $3, $4, 1)
                ON CONFLICT (operator, field_type, error_signature) DO UPDATE SET
                    rewrite_rule = EXCLUDED.rewrite_rule,
                    hit_count = error_memory.hit_count + 1,
                    updated_at = NOW()
                """,
                operator,
                field_type,
                error_signature,
                rewrite_rule,
            )

    async def get_gateway_state(self, key: str) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT value_json FROM gateway_state WHERE key = $1", key
            )
        if not row:
            return None
        val = row["value_json"]
        return json.loads(val) if isinstance(val, str) else dict(val)

    async def set_gateway_state(self, key: str, value: dict[str, Any]) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO gateway_state (key, value_json, updated_at)
                VALUES ($1, $2::jsonb, NOW())
                ON CONFLICT (key) DO UPDATE SET
                    value_json = EXCLUDED.value_json,
                    updated_at = NOW()
                """,
                key,
                json.dumps(value),
            )

    # ------------------------------------------------------------------
    # Phase 3 LinUCB Bandit Persistence & Episode Queries
    # ------------------------------------------------------------------

    async def get_latest_bandit_state(self, track: str) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT track, feature_schema_hash, feature_names, a_matrix, b_vector,
                       gamma, episode_count, updated_at
                FROM bandit_state
                WHERE track = $1
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                track,
            )
        if not row:
            return None
        d = dict(row)
        for col in ("feature_names", "a_matrix", "b_vector"):
            if isinstance(d.get(col), str):
                d[col] = json.loads(d[col])
        return d

    async def save_bandit_state(
        self,
        *,
        track: str,
        feature_schema_hash: str,
        feature_names: list[str],
        a_matrix: list[list[float]],
        b_vector: list[float],
        gamma: float,
        episode_count: int,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO bandit_state (
                    track, feature_schema_hash, feature_names, a_matrix, b_vector,
                    gamma, episode_count, updated_at
                )
                VALUES ($1, $2, $3::jsonb, $4::jsonb, $5::jsonb, $6, $7, NOW())
                ON CONFLICT (track, feature_schema_hash) DO UPDATE SET
                    feature_names = EXCLUDED.feature_names,
                    a_matrix = EXCLUDED.a_matrix,
                    b_vector = EXCLUDED.b_vector,
                    gamma = EXCLUDED.gamma,
                    episode_count = EXCLUDED.episode_count,
                    updated_at = NOW()
                """,
                track,
                feature_schema_hash,
                json.dumps(feature_names),
                json.dumps(a_matrix),
                json.dumps(b_vector),
                float(gamma),
                int(episode_count),
            )

    async def get_blueprints_ready_for_bandit_update(self, limit: int = 20) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT b.*
                FROM blueprints b
                WHERE b.bandit_updated_at IS NULL
                  AND EXISTS (
                      SELECT 1 FROM simulations s
                      WHERE s.blueprint_id = b.blueprint_id AND s.status = 'COMPLETED'
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM simulations s
                      WHERE s.blueprint_id = b.blueprint_id
                        AND (
                            s.status IN ('QUEUED', 'IN_FLIGHT', 'POLLING', 'REPAIRING', 'AUTH_PAUSED')
                            OR (s.status = 'COMPLETED' AND NOT s.funnel_processed)
                        )
                  )
                ORDER BY b.created_at ASC
                LIMIT $1
                """,
                limit,
            )
        out = []
        for r in recs:
            d = dict(r)
            if isinstance(d.get("dataset_ids"), str):
                d["dataset_ids"] = json.loads(d["dataset_ids"])
            out.append(d)
        return out

    async def get_blueprint_episode_simulations(self, blueprint_id: UUID) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT s.*, v.max_local_sc, v.ac_marginal_combo_ir
                FROM simulations s
                LEFT JOIN staging_vault v ON v.sim_id = s.sim_id
                WHERE s.blueprint_id = $1
                  AND s.status = 'COMPLETED'
                  AND COALESCE(s.rescue_depth, 0) = 0
                ORDER BY s.sharpe DESC NULLS LAST
                """,
                blueprint_id,
            )
        return [self._decode_sim_row(r) for r in recs]

    async def mark_blueprint_bandit_updated(
        self, blueprint_id: UUID, trial_count_n: int
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE blueprints
                SET bandit_updated_at = NOW(),
                    trial_count_n = GREATEST(trial_count_n, $2)
                WHERE blueprint_id = $1
                """,
                blueprint_id,
                int(trial_count_n),
            )

    async def get_dataset_crowding_priors(
        self, region: str, dataset_ids: list[str]
    ) -> dict[str, dict[str, float | None]]:
        if not dataset_ids:
            return {}
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT dataset_id, user_count, dataset_pc_pass_rate
                FROM datasets
                WHERE region = $1 AND dataset_id = ANY($2::text[])
                """,
                region,
                dataset_ids,
            )
        return {
            r["dataset_id"]: {
                "user_count": float(r["user_count"] or 0.0),
                "dataset_pc_pass_rate": (
                    float(r["dataset_pc_pass_rate"])
                    if r["dataset_pc_pass_rate"] is not None
                    else None
                ),
            }
            for r in recs
        }

    async def count_submitted_in_datasets(
        self, region: str, dataset_ids: list[str]
    ) -> int:
        if not dataset_ids:
            return 0
        async with self.pool.acquire() as conn:
            cnt = await conn.fetchval(
                """
                SELECT COUNT(DISTINCT sa.brain_alpha_id)::int
                FROM submitted_alphas sa
                WHERE sa.region = $1
                  AND EXISTS (
                      SELECT 1 FROM simulations s
                      JOIN blueprints b ON b.blueprint_id = s.blueprint_id
                      WHERE s.brain_alpha_id = sa.brain_alpha_id
                        AND b.dataset_ids ?| $2::text[]
                  )
                """,
                region,
                dataset_ids,
            )
        return int(cnt or 0)

    async def record_critic_episode(self, ep: dict[str, Any]) -> UUID | None:
        query = """
            INSERT INTO critic_episodes (
                parent_sim_id, child_sim_id, track, region,
                failure_signature, strategy_tag, diagnosis,
                parent_expr, child_expr,
                parent_sharpe, parent_fitness, parent_turnover, parent_failed_count
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
            ON CONFLICT (child_sim_id) DO NOTHING
            RETURNING episode_id
        """
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                ep["parent_sim_id"],
                ep["child_sim_id"],
                ep["track"],
                ep["region"],
                ep["failure_signature"],
                ep["strategy_tag"],
                ep.get("diagnosis", "")[:500],
                ep["parent_expr"],
                ep["child_expr"],
                ep.get("parent_sharpe"),
                ep.get("parent_fitness"),
                ep.get("parent_turnover"),
                int(ep.get("parent_failed_count", 0)),
            )
        return row["episode_id"] if row else None

    async def has_critic_episode_for_sim_or_expr(
        self,
        sim_id: UUID,
        *,
        parent_expr: str | None = None,
        region: str | None = None,
    ) -> bool:
        async with self.pool.acquire() as conn:
            exists = await conn.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM critic_episodes
                    WHERE parent_sim_id = $1 OR child_sim_id = $1
                )
                """,
                sim_id,
            )
            if exists:
                return True
            if parent_expr and region:
                same_expr = await conn.fetchval(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM critic_episodes
                        WHERE parent_expr = $1 AND region = $2
                    )
                    """,
                    parent_expr,
                    region,
                )
                return bool(same_expr)
        return False

    async def get_unresolved_critic_episodes(self, limit: int = 50) -> list[dict[str, Any]]:
        query = """
            SELECT ce.*,
                   s.status AS live_child_status,
                   s.sharpe AS live_child_sharpe,
                   s.fitness AS live_child_fitness,
                   s.turnover AS live_child_turnover,
                   s.two_year_sharpe AS live_child_two_year_sharpe,
                   s.is_checks_json AS live_child_checks_json
            FROM critic_episodes ce
            JOIN simulations s ON s.sim_id = ce.child_sim_id
            WHERE NOT ce.resolved
              AND s.status IN ('COMPLETED', 'DEAD_LETTER', 'FAILED_SYNTAX')
            ORDER BY ce.created_at ASC
            LIMIT $1
        """
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(query, limit)
        out: list[dict[str, Any]] = []
        for r in recs:
            d = dict(r)
            if isinstance(d.get("live_child_checks_json"), str):
                d["live_child_checks_json"] = json.loads(d["live_child_checks_json"])
            out.append(d)
        return out

    async def resolve_critic_episode(
        self,
        episode_id: UUID,
        *,
        child_status: str,
        child_sharpe: float | None,
        child_fitness: float | None,
        child_turnover: float | None,
        child_failed_count: int | None,
        reward: float,
    ) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE critic_episodes
                SET child_status = $2,
                    child_sharpe = $3,
                    child_fitness = $4,
                    child_turnover = $5,
                    child_failed_count = $6,
                    reward = $7,
                    resolved = TRUE,
                    resolved_at = NOW()
                WHERE episode_id = $1
                """,
                episode_id,
                child_status,
                child_sharpe,
                child_fitness,
                child_turnover,
                child_failed_count,
                float(reward),
            )

    async def get_critic_lessons(
        self,
        *,
        failure_signature: str,
        track: str,
        region: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate learned strategy performance & best/worst examples for prompting."""
        async with self.pool.acquire() as conn:
            strat_recs = await conn.fetch(
                """
                SELECT strategy_tag,
                       COUNT(*)::int AS uses,
                       AVG(reward) AS avg_reward,
                       COUNT(*) FILTER (WHERE reward > 0)::int AS wins
                FROM critic_episodes
                WHERE resolved
                  AND track = $1
                  AND (failure_signature = $2 OR $2 = '')
                GROUP BY strategy_tag
                ORDER BY AVG(reward) DESC NULLS LAST, COUNT(*) DESC
                LIMIT 6
                """,
                track,
                failure_signature,
            )
            example_recs = await conn.fetch(
                """
                SELECT strategy_tag, parent_expr, child_expr,
                       parent_sharpe, child_sharpe,
                       parent_fitness, child_fitness,
                       parent_turnover, child_turnover,
                       reward
                FROM critic_episodes
                WHERE resolved
                  AND track = $1
                  AND ($2::text IS NULL OR region = $2)
                  AND reward IS NOT NULL
                ORDER BY reward DESC
                LIMIT 3
                """,
                track,
                region,
            )
            bad_recs = await conn.fetch(
                """
                SELECT strategy_tag, child_expr, reward
                FROM critic_episodes
                WHERE resolved
                  AND track = $1
                  AND reward < 0
                ORDER BY reward ASC
                LIMIT 2
                """,
                track,
            )
        return {
            "strategies": [dict(r) for r in strat_recs],
            "best_examples": [dict(r) for r in example_recs],
            "avoid_examples": [dict(r) for r in bad_recs],
        }

    async def is_paper_mined(self, paper_key: str) -> bool:
        async with self.pool.acquire() as conn:
            val = await conn.fetchval(
                "SELECT EXISTS(SELECT 1 FROM mined_papers WHERE paper_key = $1)",
                paper_key,
            )
        return bool(val)

    async def record_mined_paper(self, paper: dict[str, Any]) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO mined_papers (
                    paper_key, source, title, url, published_date,
                    abstract_excerpt, hypotheses_generated
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (paper_key) DO UPDATE SET
                    hypotheses_generated = GREATEST(mined_papers.hypotheses_generated, EXCLUDED.hypotheses_generated)
                """,
                paper["paper_key"],
                paper["source"],
                paper["title"][:400],
                paper.get("url"),
                paper.get("published_date"),
                (paper.get("abstract_excerpt") or "")[:1000],
                int(paper.get("hypotheses_generated", 0)),
            )

    async def list_mined_papers(self, limit: int = 12) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT paper_key, source, title, url, published_date,
                       hypotheses_generated, created_at
                FROM mined_papers
                ORDER BY created_at DESC
                LIMIT $1
                """,
                limit,
            )
        return [dict(r) for r in recs]

    async def get_stage3_concept_outcomes(self, track: str) -> dict[str, list[str]]:
        """Return raw_exprs that already succeeded into Vault or exhausted Stage 3+Critic."""
        async with self.pool.acquire() as conn:
            vault_recs = await conn.fetch(
                """
                SELECT DISTINCT s.raw_expr
                FROM staging_vault v
                JOIN simulations s ON s.sim_id = v.sim_id
                WHERE v.track = $1 AND v.status IN ('CANDIDATE', 'SUBMITTED')
                """,
                track,
            )
            exhausted_recs = await conn.fetch(
                """
                SELECT s.raw_expr
                FROM simulations s
                WHERE s.track = $1
                  AND s.stage = 3
                  AND s.status = 'COMPLETED'
                  AND s.funnel_processed
                  AND NOT EXISTS (
                      SELECT 1 FROM staging_vault v
                      WHERE v.sim_id = s.sim_id
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM critic_episodes ce
                      WHERE ce.parent_sim_id = s.sim_id AND NOT ce.resolved
                  )
                GROUP BY s.raw_expr
                HAVING COUNT(*) >= 8
                """,
                track,
            )
        return {
            "vaulted_exprs": [str(r["raw_expr"]) for r in vault_recs],
            "exhausted_exprs": [str(r["raw_expr"]) for r in exhausted_recs],
        }

    async def count_rescue_children(self, parent_sim_id: UUID) -> int:
        async with self.pool.acquire() as conn:
            cnt = await conn.fetchval(
                """
                SELECT COUNT(*)::int FROM simulations
                WHERE parent_sim_id = $1 AND rescue_reason IS NOT NULL
                """,
                parent_sim_id,
            )
        return int(cnt or 0)

    async def get_rescue_conversion_stats(self) -> list[dict[str, Any]]:
        """Summarize Japan/IC rescue attempts, completions & Staging Vault conversions."""
        async with self.pool.acquire() as conn:
            recs = await conn.fetch(
                """
                SELECT s.rescue_reason,
                       s.status,
                       COUNT(*)::int AS cnt,
                       ROUND(AVG(s.sharpe)::numeric, 3) AS avg_sharpe,
                       COUNT(v.vault_id)::int AS vaulted_cnt
                FROM simulations s
                LEFT JOIN staging_vault v ON v.sim_id = s.sim_id
                WHERE s.rescue_reason IS NOT NULL
                GROUP BY s.rescue_reason, s.status
                ORDER BY s.rescue_reason, s.status
                """
            )
        return [dict(r) for r in recs]

    @staticmethod
    def _decode_sim_row(rec: asyncpg.Record) -> dict[str, Any]:
        d = dict(rec)
        for col in ("settings_json", "is_checks_json", "themes_json"):
            if isinstance(d.get(col), str):
                d[col] = json.loads(d[col])
        return d
