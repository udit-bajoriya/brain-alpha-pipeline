"""Phase 1 Bootstrap Profiler: dataset/field sync, active-alpha PnL backfill, seed feeder (FIX-06)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from src.ast_engine.expander import BlueprintExpander
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings
from src.db.pnl_store import PnLStore, pnl_records_to_daily_returns
from src.db.postgres import Database
from src.gateway.brain_client import BrainAuthManager
from src.learning.bandit import BanditEngine


def _normalize_field_type(raw_type: Any) -> str:
    ft = str(raw_type or "MATRIX").upper()
    if ft in ("MATRIX", "VECTOR", "GROUP", "UNIVERSE"):
        return ft
    return "MATRIX"


class BrainProfiler:
    """Syncs BRAIN datasets/data_fields, historical submitted alphas, and seeds starter blueprints."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        pnl_store: PnLStore,
        auth: BrainAuthManager,
    ) -> None:
        self.settings = settings
        self.db = db
        self.pnl_store = pnl_store
        self.auth = auth

    async def sync_fields(
        self,
        *,
        region: str = "USA",
        delay: int = 1,
        universe: str = "TOP3000",
        limit: int = 500,
    ) -> dict[str, int]:
        ds_rows: list[dict[str, Any]] = []
        ds_offset = 0
        while True:
            ds_resp = await self.auth.request(
                "GET",
                "/data-sets",
                params={
                    "region": region,
                    "delay": delay,
                    "universe": universe,
                    "instrumentType": "EQUITY",
                    "limit": 50,
                    "offset": ds_offset,
                },
            )
            if ds_resp.status_code != 200 or not ds_resp.content:
                break
            ds_items = ds_resp.json().get("results", [])
            if not ds_items:
                break
            for d in ds_items:
                if not d.get("id"):
                    continue
                ds_rows.append(
                    {
                        "dataset_id": str(d["id"]),
                        "region": region,
                        "delay": delay,
                        "universe": universe,
                        "name": d.get("name"),
                        "category": (d.get("category") or {}).get("id")
                        if isinstance(d.get("category"), dict)
                        else d.get("category"),
                        "coverage": d.get("coverage"),
                        "alpha_count": d.get("alphaCount", 0),
                        "user_count": d.get("userCount", 0),
                        "is_deprecated": False,
                    }
                )
            ds_offset += len(ds_items)
            if len(ds_items) < 50:
                break
        ds_count = await self.db.upsert_datasets(ds_rows)

        field_rows: list[dict[str, Any]] = []
        offset = 0
        page_size = min(50, limit)
        while len(field_rows) < limit:
            resp = await self.auth.request(
                "GET",
                "/data-fields",
                params={
                    "region": region,
                    "delay": delay,
                    "universe": universe,
                    "instrumentType": "EQUITY",
                    "limit": page_size,
                    "offset": offset,
                },
            )
            if resp.status_code != 200:
                break
            results = resp.json().get("results", [])
            if not results:
                break
            for item in results:
                ds = item.get("dataset")
                dataset_id = ds.get("id") if isinstance(ds, dict) else (ds or "unknown")
                field_rows.append(
                    {
                        "field_id": str(item["id"]),
                        "dataset_id": str(dataset_id),
                        "region": region,
                        "delay": delay,
                        "universe": universe,
                        "field_type": _normalize_field_type(item.get("type")),
                        "description": item.get("description"),
                        "coverage": item.get("coverage"),
                        "alpha_count": item.get("alphaCount", 0),
                        "user_count": item.get("userCount", 0),
                        "is_deprecated": False,
                    }
                )
            offset += len(results)
            if len(results) < page_size:
                break

        fld_count = await self.db.upsert_data_fields(field_rows[:limit])

        # Ensure core price-volume fields (pv1: close, volume, returns, vwap, adv20) are always synced
        pv_resp = await self.auth.request(
            "GET",
            "/data-fields",
            params={
                "region": region,
                "delay": delay,
                "universe": universe,
                "instrumentType": "EQUITY",
                "dataset.id": "pv1",
                "limit": 50,
            },
        )
        if pv_resp.status_code == 200 and pv_resp.content:
            pv_rows = [
                {
                    "field_id": str(item["id"]),
                    "dataset_id": "pv1",
                    "region": region,
                    "delay": delay,
                    "universe": universe,
                    "field_type": _normalize_field_type(item.get("type")),
                    "description": item.get("description"),
                    "coverage": item.get("coverage"),
                    "alpha_count": item.get("alphaCount", 0),
                    "user_count": item.get("userCount", 0),
                    "is_deprecated": False,
                }
                for item in pv_resp.json().get("results", [])
                if item.get("id")
            ]
            fld_count += await self.db.upsert_data_fields(pv_rows)

        return {"datasets": ds_count, "data_fields": fld_count}

    async def sync_active_alphas(self, limit: int = 200) -> int:
        """Backfill existing submitted/active OS alphas and their daily PnL curves (FIX-07)."""
        offset = 0
        synced = 0
        while synced < limit:
            resp = await self.auth.request(
                "GET",
                "/users/self/alphas",
                params={"status": "ACTIVE", "limit": 50, "offset": offset},
            )
            if resp.status_code != 200:
                break
            results = resp.json().get("results", [])
            if not results:
                break

            for alpha in results:
                aid = str(alpha["id"])
                settings_blk = alpha.get("settings") or {}
                region = str(settings_blk.get("region") or "USA")
                classifications = alpha.get("classifications") or []
                is_pp = any("power pool" in str(c).lower() for c in classifications)
                themes = alpha.get("themes") or []
                theme_id = str(themes[0].get("id") or themes[0].get("theme_id")) if themes else None
                if theme_id:
                    existing_themes = {t["theme_id"] for t in await self.db.list_themes()}
                    if theme_id not in existing_themes:
                        await self.db.upsert_theme(
                            {
                                "theme_id": theme_id,
                                "name": str(themes[0].get("name") or theme_id),
                                "region": region,
                                "delay": int(settings_blk.get("delay", 1)),
                                "universe": str(settings_blk.get("universe") or "TOP3000"),
                                "eligible_datasets": [],
                                "multiplier": float(themes[0].get("multiplier", 1.0)),
                                "status": "EXPIRED",
                            }
                        )

                pnl_resp = await self.auth.request_with_202_poll(
                    "GET", f"/alphas/{aid}/recordsets/pnl"
                )
                is_end_date: date | None = None
                if pnl_resp.status_code == 200 and pnl_resp.content:
                    records = pnl_resp.json().get("records", [])
                    if records:
                        daily = pnl_records_to_daily_returns(records, mask_leading_flat_zeros=True)
                        self.pnl_store.upsert_returns(region, aid, daily, candidate=False)
                        if not daily.empty:
                            is_end_date = daily.index.max().date()

                await self.db.upsert_submitted_alpha(
                    {
                        "brain_alpha_id": aid,
                        "region": region,
                        "track": "POWER_POOL" if is_pp else "REGULAR",
                        "theme_id": theme_id,
                        "is_end_date": is_end_date,
                        "in_sc_pool": True,
                        "in_active_combo": is_pp,
                        "os_sharpe": (alpha.get("os") or {}).get("sharpe"),
                    }
                )
                synced += 1

            offset += len(results)
            if len(results) < 50:
                break
        return synced

    async def seed_starter_blueprints_and_enqueue(
        self,
        *,
        blueprints_path: Path | None = None,
        max_per_blueprint: int | None = None,
    ) -> dict[str, int]:
        s1_cfg = self.settings.funnel.get("stage1", {})
        per_bp_limit = (
            int(max_per_blueprint)
            if max_per_blueprint is not None
            else int(s1_cfg.get("max_per_blueprint", 9))
        )
        max_queued_per_track = int(s1_cfg.get("max_queued_per_track", 60))
        queued_by_track = {
            "REGULAR": await self.db.count_queued_simulations(stage=1, track="REGULAR"),
            "POWER_POOL": await self.db.count_queued_simulations(stage=1, track="POWER_POOL"),
        }

        path = blueprints_path or (self.settings.project_root / "config" / "starter_blueprints.json")
        templates = json.loads(path.read_text(encoding="utf-8"))
        bandit = BanditEngine(self.settings, self.db, self.pnl_store)
        reg_ranked = await bandit.rank_blueprints(
            [t for t in templates if t["track"] == "REGULAR"], track="REGULAR"
        )
        pp_ranked = await bandit.rank_blueprints(
            [t for t in templates if t["track"] == "POWER_POOL"], track="POWER_POOL"
        )
        templates = reg_ranked + pp_ranked

        pp_state = await self.db.get_gateway_state("power_pool_track") or {}
        pp_paused = bool(pp_state.get("paused", False))
        active_themes = await self.db.list_themes(statuses=["VERIFIED_ACTIVE"])

        validator = FastExprValidator(
            max_ops_post_wrap=self.settings.power_pool.max_ops_post_wrap,
            stage1_max_ops_raw=self.settings.power_pool.stage1_max_ops_raw,
            stage1_max_ops_with_sign_absorption=self.settings.power_pool.stage1_max_ops_with_sign_absorption,
            max_unique_fields=self.settings.power_pool.max_unique_fields,
        )
        expander = BlueprintExpander(
            validator,
            self.settings.simulation_defaults,
            region_defaults=self.settings.regions,
        )

        inserted_bps = 0
        enqueued_sims = 0
        used_counts_cache: dict[tuple[str, int], dict[str, int]] = {}

        for tpl in templates:
            track = tpl["track"]
            if track == "REGULAR" and not self.settings.regular.enabled:
                continue
            if track == "POWER_POOL" and (not self.settings.power_pool.enabled or pp_paused):
                continue
            headroom = max_queued_per_track - queued_by_track.get(track, 0)
            if headroom <= 0:
                continue

            target_themes = active_themes if (track == "POWER_POOL" and active_themes) else [None]
            for theme in target_themes:
                region = theme["region"] if theme else tpl["region"]
                universe = theme["universe"] if theme else tpl["universe"]
                delay = int(theme["delay"]) if theme else int(tpl["delay"])
                theme_datasets = (theme.get("eligible_datasets") or []) if theme else []
                if theme:
                    existing_theme_fields = await self.db.query_fields(
                        region=region, delay=delay, universe=universe, limit=1
                    )
                    if not existing_theme_fields:
                        await self.sync_fields(
                            region=region, delay=delay, universe=universe, limit=300
                        )
                neutralization = (
                    (theme.get("required_neutralization") if theme else None)
                    or tpl.get("neutralization")
                )

                fields_by_slot: dict[str, list[dict[str, Any]]] = {}
                used_datasets: set[str] = set()
                missing_slot = False
                if (region, delay) not in used_counts_cache:
                    used_counts_cache[(region, delay)] = await self.db.get_used_field_counts(
                        region, delay
                    )
                used_counts = used_counts_cache[(region, delay)]

                for sname, sspec in tpl["slots"].items():
                    if isinstance(sspec, list):
                        continue
                    slot_limit = int(sspec.get("limit", 20))
                    pool_limit = max(80, slot_limit * 4) if not sspec.get("field_ids") else slot_limit
                    rows = await self.db.query_fields(
                        region=region,
                        delay=delay,
                        universe=universe,
                        field_types=sspec.get("types"),
                        dataset_ids=(
                            theme_datasets
                            if (theme_datasets and not sspec.get("field_ids"))
                            else None
                        ),
                        field_ids=sspec.get("field_ids"),
                        limit=pool_limit,
                    )
                    if not rows and theme_datasets:
                        rows = await self.db.query_fields(
                            region=region,
                            delay=delay,
                            universe=universe,
                            field_types=sspec.get("types"),
                            field_ids=sspec.get("field_ids"),
                            limit=pool_limit,
                        )
                    if not rows:
                        missing_slot = True
                        break
                    if not sspec.get("field_ids"):
                        rows = sorted(
                            rows,
                            key=lambda r: (
                                used_counts.get(str(r["field_id"]), 0),
                                -float(r.get("coverage") or 0.0),
                                str(r["field_id"]),
                            ),
                        )[:slot_limit]
                        for r in rows:
                            fid = str(r["field_id"])
                            used_counts[fid] = used_counts.get(fid, 0) + 1
                    fields_by_slot[sname] = rows
                    used_datasets.update(str(r["dataset_id"]) for r in rows)

                if missing_slot:
                    continue

                bp_id = await self.db.insert_blueprint(
                    {
                        "track": track,
                        "template_family": tpl["template_family"],
                        "template_expr": tpl["template_expr"],
                        "hypothesis": tpl["hypothesis"],
                        "region": region,
                        "universe": universe,
                        "delay": delay,
                        "dataset_ids": sorted(used_datasets),
                        "theme_id": theme["theme_id"] if theme else None,
                    }
                )
                inserted_bps += 1

                s1_matrix = self.settings.funnel.get("stage1_matrix", {})
                s1_neuts = (
                    [str(theme["required_neutralization"])]
                    if (theme and theme.get("required_neutralization"))
                    else list(
                        (s1_matrix.get("neutralizations_by_region") or {}).get(
                            region, [tpl.get("neutralization") or "SUBINDUSTRY"]
                        )
                    )
                )
                s1_univs = list(
                    (s1_matrix.get("universes_by_region") or {}).get(region, [universe])
                )

                cands = expander.expand_blueprint(
                    blueprint_id=bp_id,
                    track=track,
                    template_expr=tpl["template_expr"],
                    region=region,
                    universe=universe,
                    delay=delay,
                    slots=tpl["slots"],
                    fields_by_slot=fields_by_slot,
                    theme_id=theme["theme_id"] if theme else None,
                    neutralization=neutralization,
                    neutralizations=s1_neuts,
                    universes=s1_univs,
                    decay=tpl.get("decay"),
                    truncation=tpl.get("truncation"),
                    max_candidates=min(per_bp_limit, max_queued_per_track - queued_by_track.get(track, 0)),
                )
                for cand in cands:
                    if queued_by_track.get(track, 0) >= max_queued_per_track:
                        break
                    sim_id = await self.db.enqueue_simulation(
                        {
                            "blueprint_id": cand.blueprint_id,
                            "track": cand.track,
                            "stage": cand.stage,
                            "theme_id": cand.theme_id,
                            "raw_expr": cand.raw_expr,
                            "canonical_abs_hash": cand.canonical_abs_hash,
                            "sign_bit": cand.sign_bit,
                            "settings_hash": cand.settings_hash,
                            "settings_json": cand.settings_json,
                            "op_count_post_wrap": cand.op_count_post_wrap,
                            "unique_field_count_post_wrap": cand.unique_field_count_post_wrap,
                        }
                    )
                    if sim_id is not None:
                        enqueued_sims += 1
                        queued_by_track[track] = queued_by_track.get(track, 0) + 1

        return {"blueprints": inserted_bps, "enqueued_simulations": enqueued_sims}

    async def replenish_stage1_if_low(self) -> int:
        """Keep diverse untested Stage 1 candidates topped up so Stage 1 never stalls."""
        s1_cfg = self.settings.funnel.get("stage1", {})
        min_queued = int(s1_cfg.get("min_queued_per_track", 12))
        pp_state = await self.db.get_gateway_state("power_pool_track") or {}
        pp_paused = bool(pp_state.get("paused", False))

        low = (
            self.settings.regular.enabled
            and await self.db.count_queued_simulations(stage=1, track="REGULAR") < min_queued
        )
        if self.settings.power_pool.enabled and not pp_paused and not low:
            low = await self.db.count_queued_simulations(stage=1, track="POWER_POOL") < min_queued
        if not low:
            return 0

        added = 0
        for rel in ("generated_blueprints.json", "starter_blueprints.json"):
            bp_path = self.settings.project_root / "config" / rel
            if bp_path.exists():
                res = await self.seed_starter_blueprints_and_enqueue(blueprints_path=bp_path)
                added += int(res.get("enqueued_simulations", 0))
        return added
