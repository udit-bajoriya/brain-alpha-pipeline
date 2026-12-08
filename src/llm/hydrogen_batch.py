"""Phase 2 08:00 AM T-1 Pipelined Daily Batch Client (< 15,000 tokens/day, FIX-05)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.expander import BlueprintExpander
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings
from src.db.postgres import Database
from src.llm.ollama_client import OllamaClient
from src.mining.hypothesis_sync import HypothesisSyncManager


class HydrogenBlueprintSpec(BaseModel):
    track: Literal["REGULAR", "POWER_POOL"]
    template_family: str
    template_expr: str
    hypothesis: str = Field(min_length=20)
    region: str
    universe: str
    delay: int = 1
    dataset_ids: list[str] = Field(default_factory=list)
    theme_id: str | None = None
    slots: dict[str, Any] = Field(default_factory=dict)


class HydrogenDecorrelationRewrite(BaseModel):
    sim_id: str
    rewritten_expr: str


class HydrogenVaultRationale(BaseModel):
    sim_id: str
    rationale_text: str = Field(min_length=100)


class HydrogenBatchResponse(BaseModel):
    blueprints: list[HydrogenBlueprintSpec] = Field(default_factory=list)
    decorrelation_rewrites: list[HydrogenDecorrelationRewrite] = Field(default_factory=list)
    vault_rationales: list[HydrogenVaultRationale] = Field(default_factory=list)


@dataclass(frozen=True)
class HydrogenBatchSummary:
    provider: str
    tokens_used_today: int
    tokens_this_call: int
    blueprints_added: int
    sims_enqueued: int
    decorrelations_enqueued: int
    rationales_updated: int


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_SYSTEM_PROMPT = (
    "You are an expert quantitative researcher for WorldQuant BRAIN FastExpr. "
    "Return ONLY valid JSON matching this exact shape:\n"
    '{"blueprints":[{"track":"REGULAR","template_family":"reg_example","template_expr":"group_neutralize(ts_zscore({f1},{d1}),{grp})","hypothesis":"Cross-sectional z-score momentum normalized by subindustry captures persistent alpha.","region":"USA","universe":"TOP3000","delay":1,"dataset_ids":["pv1"],"theme_id":null,"slots":{"f1":{"types":["MATRIX","VECTOR"],"limit":15},"d1":[10,20,60],"grp":["subindustry","industry"]}}],"decorrelation_rewrites":[{"sim_id":"<uuid>","rewritten_expr":"..."}],"vault_rationales":[{"sim_id":"<uuid>","rationale_text":">=100 char rationale"}]}\n'
    "Rules: single-expression ASTs only (no semicolons/assignments); "
    "use only placeholders {f1}, {f2}, {d1}, {d2}, {grp} matching keys in slots; "
    "Power Pool templates <= 6 operators (or 7 with A-B sign absorption) and <= 3 non-grouping fields; "
    "never use trade_when(cond, alpha, -1) or trade_when(cond, alpha, 0); "
    "all vault_rationales must be >= 100 characters explaining the economic mechanism."
)


class HydrogenBatchClient:
    """Executes the daily 08:00 AM prompt-cached batch within < 15,000 tokens/day."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        validator: FastExprValidator,
        ollama: OllamaClient | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.validator = validator
        self.ollama = ollama
        self.daily_token_budget = int(settings.llm.daily_api_token_budget)

    async def _get_daily_usage(self) -> dict[str, Any]:
        today_str = date.today().isoformat()
        state = await self.db.get_gateway_state("hydrogen_token_budget") or {}
        if state.get("date") != today_str:
            return {"date": today_str, "tokens_used": 0}
        return {"date": today_str, "tokens_used": int(state.get("tokens_used", 0))}

    async def _record_daily_usage(self, tokens: int) -> int:
        usage = await self._get_daily_usage()
        total = usage["tokens_used"] + max(0, int(tokens))
        await self.db.set_gateway_state(
            "hydrogen_token_budget",
            {"date": usage["date"], "tokens_used": total},
        )
        return total

    def _build_pruned_prompt(
        self,
        *,
        near_misses: list[dict[str, Any]],
        vault_items: list[dict[str, Any]],
        active_themes: list[dict[str, Any]],
        top_datasets: list[str],
    ) -> str:
        compact_nm = [
            {
                "sim_id": str(s["sim_id"]),
                "track": s["track"],
                "sharpe": round(float(s.get("sharpe") or 0.0), 2),
                "expr": s["raw_expr"],
            }
            for s in near_misses[:8]
        ]
        compact_vault = [
            {
                "sim_id": str(v["sim_id"]),
                "track": v["track"],
                "sharpe": round(float(v.get("sharpe") or 0.0), 2),
                "expr": v.get("raw_expr", ""),
            }
            for v in vault_items[:5]
            if not v.get("rationale_text")
        ]
        compact_themes = [
            {
                "theme_id": t["theme_id"],
                "region": t["region"],
                "universe": t["universe"],
                "datasets": (t.get("eligible_datasets") or [])[:5],
            }
            for t in active_themes[:5]
        ]
        has_cloud = bool(
            os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("HYDROGEN_API_KEY", "").strip()
        )
        payload = {
            "target_blueprint_count": (
                "15-20 (mix REGULAR and POWER_POOL if active_themes non-empty)"
                if has_cloud
                else "4 concise high-signal REGULAR blueprints (or POWER_POOL if active_themes non-empty)"
            ),
            "top_datasets": top_datasets[:12],
            "active_themes": compact_themes,
            "near_misses_to_decorrelate": compact_nm[:3] if not has_cloud else compact_nm,
            "vault_items_needing_100char_rationales": compact_vault,
        }
        return json.dumps(payload, separators=(",", ":"))

    async def _call_provider(self, user_prompt: str) -> tuple[str, int, str]:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("HYDROGEN_API_KEY", "").strip()
        openai_url = os.getenv("HYDROGEN_API_URL", "").strip()
        model_id = os.getenv("HYDROGEN_MODEL_ID", "gemini-2.5-flash").strip()

        if openai_url and gemini_key:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    openai_url,
                    headers={"Authorization": f"Bearer {gemini_key}"},
                    json={
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": _SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.4,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                tokens = int((data.get("usage") or {}).get("total_tokens", len(user_prompt) // 4 + len(text) // 4))
                return text, tokens, f"openai_compat:{model_id}"

        if gemini_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    url,
                    params={"key": gemini_key},
                    json={
                        "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {
                            "temperature": 0.4,
                            "responseMimeType": "application/json",
                        },
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                usage_meta = data.get("usageMetadata") or {}
                tokens = int(
                    usage_meta.get("totalTokenCount")
                    or (len(user_prompt) // 4 + len(text) // 4)
                )
                return text, tokens, f"gemini:{model_id}"

        # Local Ollama zero-API-token fallback
        client = OllamaClient(
            base_url=self.settings.llm.ollama_url,
            model=self.settings.llm.model_alias,
            num_ctx=self.settings.llm.num_ctx,
            think=self.settings.llm.think,
            timeout_sec=240.0,
        )
        try:
            res = await client.chat(
                f"{_SYSTEM_PROMPT}\n\nINPUT:\n{user_prompt}",
                temperature=0.3,
                response_format="json",
                num_predict=1100,
            )
            text = (res.get("message") or {}).get("content", "{}")
            tokens = int(res.get("prompt_eval_count", 0)) + int(res.get("eval_count", 0))
            return text, tokens, f"ollama:{client.model}"
        finally:
            await client.close()

    @staticmethod
    def parse_batch_json(raw_text: str) -> HydrogenBatchResponse:
        match = _JSON_BLOCK_RE.search(raw_text)
        cleaned = match.group(0) if match else raw_text
        return HydrogenBatchResponse.model_validate_json(cleaned)

    async def generate_and_apply_daily_batch(
        self,
        *,
        max_per_blueprint: int | None = None,
    ) -> HydrogenBatchSummary:
        usage = await self._get_daily_usage()
        if usage["tokens_used"] >= self.daily_token_budget:
            return HydrogenBatchSummary(
                provider="budget_exhausted",
                tokens_used_today=usage["tokens_used"],
                tokens_this_call=0,
                blueprints_added=0,
                sims_enqueued=0,
                decorrelations_enqueued=0,
                rationales_updated=0,
            )

        near_misses = await self.db.get_near_miss_simulations(min_sharpe=0.75, limit=8)
        vault_items = await self.db.list_staging_vault(status="CANDIDATE")
        active_themes = await self.db.list_themes(statuses=["VERIFIED_ACTIVE"])
        uc_map = await self.db.list_dataset_user_counts("USA")
        top_datasets = sorted(uc_map.keys())[:12]

        prompt = self._build_pruned_prompt(
            near_misses=near_misses,
            vault_items=vault_items,
            active_themes=active_themes,
            top_datasets=top_datasets,
        )
        raw_text, tokens_used, provider = await self._call_provider(prompt)
        total_today = await self._record_daily_usage(tokens_used if not provider.startswith("ollama:") else 0)

        try:
            batch = self.parse_batch_json(raw_text)
        except Exception:
            return HydrogenBatchSummary(
                provider=provider,
                tokens_used_today=total_today,
                tokens_this_call=tokens_used,
                blueprints_added=0,
                sims_enqueued=0,
                decorrelations_enqueued=0,
                rationales_updated=0,
            )

        expander = BlueprintExpander(
            self.validator,
            self.settings.simulation_defaults,
            region_defaults=self.settings.regions,
        )
        pp_paused = bool((await self.db.get_gateway_state("power_pool_track") or {}).get("paused", False))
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
        s1_matrix = self.settings.funnel.get("stage1_matrix", {})
        themes_by_id = {t["theme_id"]: t for t in active_themes}

        bps_added = 0
        sims_enqueued = 0
        for bp in batch.blueprints:
            if bp.track == "POWER_POOL" and pp_paused:
                continue
            bp_id = await self.db.insert_blueprint(bp.model_dump())
            bps_added += 1
            headroom = max_queued_per_track - queued_by_track.get(bp.track, 0)
            if headroom <= 0:
                continue

            fields_by_slot: dict[str, list[dict[str, Any]]] = {}
            missing_slot = False
            for sname, sspec in bp.slots.items():
                if isinstance(sspec, list):
                    continue
                spec_dict = sspec if isinstance(sspec, dict) else {}
                rows = await self.db.query_fields(
                    region=bp.region,
                    delay=bp.delay,
                    universe=bp.universe,
                    field_types=spec_dict.get("types"),
                    dataset_ids=bp.dataset_ids or None,
                    field_ids=spec_dict.get("field_ids"),
                    limit=int(spec_dict.get("limit", 15)),
                )
                if not rows:
                    missing_slot = True
                    break
                fields_by_slot[sname] = rows

            if missing_slot:
                continue

            region = bp.region.upper()
            req_n = (themes_by_id.get(bp.theme_id) or {}).get("required_neutralization") if bp.theme_id else None
            s1_neuts = (
                [str(req_n)]
                if req_n
                else list(
                    (s1_matrix.get("neutralizations_by_region") or {}).get(region, ["SUBINDUSTRY"])
                )
            )
            s1_univs = list(
                (s1_matrix.get("universes_by_region") or {}).get(region, [bp.universe])
            )
            cands = expander.expand_blueprint(
                blueprint_id=bp_id,
                track=bp.track,
                template_expr=bp.template_expr,
                region=bp.region,
                universe=bp.universe,
                delay=bp.delay,
                slots=bp.slots,
                fields_by_slot=fields_by_slot,
                theme_id=bp.theme_id,
                neutralizations=s1_neuts,
                universes=s1_univs,
                max_candidates=min(per_bp_limit, headroom),
            )
            for c in cands:
                if queued_by_track.get(c.track, 0) >= max_queued_per_track:
                    break
                sid = await self.db.enqueue_simulation(
                    {
                        "blueprint_id": c.blueprint_id,
                        "track": c.track,
                        "stage": 1,
                        "theme_id": c.theme_id,
                        "raw_expr": c.raw_expr,
                        "canonical_abs_hash": c.canonical_abs_hash,
                        "sign_bit": c.sign_bit,
                        "settings_hash": c.settings_hash,
                        "settings_json": c.settings_json,
                        "op_count_post_wrap": c.op_count_post_wrap,
                        "unique_field_count_post_wrap": c.unique_field_count_post_wrap,
                    }
                )
                if sid is not None:
                    sims_enqueued += 1
                    queued_by_track[c.track] = queued_by_track.get(c.track, 0) + 1

        nm_by_id = {str(s["sim_id"]): s for s in near_misses}
        dec_enqueued = 0
        for rw in batch.decorrelation_rewrites:
            orig = nm_by_id.get(rw.sim_id)
            if not orig:
                continue
            rep = self.validator.validate(rw.rewritten_expr, track=orig["track"], stage=2)
            if not rep.valid:
                continue
            canon = canonicalize(rw.rewritten_expr)
            s_json = orig["settings_json"]
            sid = await self.db.enqueue_simulation(
                {
                    "blueprint_id": orig.get("blueprint_id"),
                    "parent_sim_id": orig["sim_id"],
                    "decorrelation_parent_id": orig["sim_id"],
                    "track": orig["track"],
                    "stage": 2,
                    "theme_id": orig.get("theme_id"),
                    "raw_expr": rw.rewritten_expr,
                    "canonical_abs_hash": canon.canonical_abs_hash,
                    "sign_bit": canon.sign_bit,
                    "settings_hash": compute_settings_hash(s_json),
                    "settings_json": s_json,
                    "op_count_post_wrap": rep.op_count_post_wrap,
                    "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
                }
            )
            if sid is not None:
                dec_enqueued += 1

        rat_updated = 0
        for rat in batch.vault_rationales:
            try:
                from uuid import UUID

                await self.db.update_vault_rationale(UUID(rat.sim_id), rat.rationale_text)
                rat_updated += 1
            except Exception:
                continue

        try:
            await HypothesisSyncManager(
                self.settings, self.db, self.validator, ollama=self.ollama
            ).sync()
        except Exception:
            pass

        return HydrogenBatchSummary(
            provider=provider,
            tokens_used_today=total_today,
            tokens_this_call=tokens_used,
            blueprints_added=bps_added,
            sims_enqueued=sims_enqueued,
            decorrelations_enqueued=dec_enqueued,
            rationales_updated=rat_updated,
        )
