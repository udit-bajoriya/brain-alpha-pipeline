"""Self-learning Ollama critic that diagnoses Stage 3 near-misses & tracks repair rewards."""

from __future__ import annotations

import json
import re
from typing import Any

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings
from src.db.postgres import Database
from src.llm.ollama_client import OllamaClient, extract_clean_expression


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_ACTIONABLE_CHECKS = {
    "LOW_SHARPE",
    "LOW_FITNESS",
    "HIGH_TURNOVER",
    "LOW_TURNOVER",
    "CONCENTRATED_WEIGHT",
    "LOW_2Y_SHARPE",
    "LOW_SUB_UNIVERSE_SHARPE",
    "LOW_INVESTABILITY_CONSTRAINED_SHARPE",
    "LOW_ASI_JPN_SHARPE",
    "LONG_SHORT_BALANCE",
    "UNITS",
}

_VALID_STRATEGY_TAGS = {
    "ts_decay_wrap",
    "window_extend",
    "rank_winsorize",
    "group_neutralize_adjust",
    "sign_flip",
    "smooth_ratio",
    "decay_or_neut_tune",
    "custom_ollama",
}


def extract_actionable_failures(
    checks: list[dict[str, Any]] | None,
    *,
    sharpe: float | None = None,
    fitness: float | None = None,
    turnover: float | None = None,
    two_year_sharpe: float | None = None,
    track: str = "REGULAR",
) -> list[str]:
    """Return canonical sorted failure tags for critic prompting and reward attribution."""
    tags: set[str] = set()
    for chk in checks or []:
        name = str(chk.get("name", "")).upper()
        result = str(chk.get("result", "")).upper()
        if result in ("FAIL", "WARNING") and (
            name in _ACTIONABLE_CHECKS or name.startswith("LOW_ROBUST_UNIVERSE_")
        ):
            tags.add("LOW_ROBUST_UNIVERSE" if name.startswith("LOW_ROBUST_UNIVERSE_") else name)

    if turnover is not None and float(turnover) > 0.70:
        tags.add("HIGH_TURNOVER")
    if fitness is not None and float(fitness) < 1.0:
        tags.add("LOW_FITNESS")
    sr_floor = 1.00 if track == "POWER_POOL" else 1.58
    if sharpe is not None and float(sharpe) < sr_floor:
        tags.add("LOW_SHARPE")
    if (
        sharpe is not None
        and two_year_sharpe is not None
        and float(sharpe) > 0
        and float(two_year_sharpe) < 0.70 * float(sharpe)
    ):
        tags.add("LOW_2Y_SHARPE")
    return sorted(tags)


def compute_critic_reward(
    *,
    parent_sharpe: float | None,
    parent_fitness: float | None,
    parent_turnover: float | None,
    parent_failed_count: int,
    failure_signature: str,
    child_status: str,
    child_sharpe: float | None,
    child_fitness: float | None,
    child_turnover: float | None,
    child_failed_count: int | None,
) -> float:
    """Quantify whether a critic repair genuinely moved metrics toward IS submission checks."""
    if child_status in ("DEAD_LETTER", "FAILED_SYNTAX"):
        return -1.0

    reward = 0.0
    p_sr = float(parent_sharpe or 0.0)
    c_sr = float(child_sharpe or 0.0)
    p_fit = float(parent_fitness or 0.0)
    c_fit = float(child_fitness or 0.0)
    p_to = float(parent_turnover or 0.0)
    c_to = float(child_turnover or 0.0)

    if child_failed_count is not None:
        reward += max(-1.5, min(2.0, (parent_failed_count - child_failed_count) * 0.5))
        if child_failed_count == 0 and c_sr >= 1.50:
            reward += 2.0

    reward += max(-1.0, min(1.5, (c_fit - p_fit) * 0.8))
    reward += max(-1.0, min(1.0, (c_sr - p_sr) * 0.35))

    if "HIGH_TURNOVER" in failure_signature and child_turnover is not None:
        reward += max(-1.0, min(1.5, (p_to - c_to) * 1.5))
        if c_to <= 0.70:
            reward += 0.75

    return round(reward, 4)


class Stage3Critic:
    """Diagnoses promising failed Stage 3 alphas, emits validated repairs, and learns from outcomes."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        validator: FastExprValidator,
        ollama: OllamaClient,
    ) -> None:
        self.settings = settings
        self.db = db
        self.validator = validator
        self.ollama = ollama

    async def learn_from_outcomes(self, limit: int = 50) -> int:
        """Resolve completed/failed critic repairs and update quantitative rewards."""
        pending = await self.db.get_unresolved_critic_episodes(limit=limit)
        resolved = 0
        for ep in pending:
            c_status = str(ep["live_child_status"])
            c_checks = ep.get("live_child_checks_json") or []
            c_sharpe = ep.get("live_child_sharpe")
            c_fit = ep.get("live_child_fitness")
            c_to = ep.get("live_child_turnover")
            c_two_yr = ep.get("live_child_two_year_sharpe")

            c_failed = (
                len(
                    extract_actionable_failures(
                        c_checks,
                        sharpe=c_sharpe,
                        fitness=c_fit,
                        turnover=c_to,
                        two_year_sharpe=c_two_yr,
                        track=str(ep["track"]),
                    )
                )
                if c_status == "COMPLETED"
                else None
            )

            reward = compute_critic_reward(
                parent_sharpe=ep.get("parent_sharpe"),
                parent_fitness=ep.get("parent_fitness"),
                parent_turnover=ep.get("parent_turnover"),
                parent_failed_count=int(ep.get("parent_failed_count") or 0),
                failure_signature=str(ep["failure_signature"]),
                child_status=c_status,
                child_sharpe=c_sharpe,
                child_fitness=c_fit,
                child_turnover=c_to,
                child_failed_count=c_failed,
            )
            await self.db.resolve_critic_episode(
                ep["episode_id"],
                child_status=c_status,
                child_sharpe=c_sharpe,
                child_fitness=c_fit,
                child_turnover=c_to,
                child_failed_count=c_failed,
                reward=reward,
            )
            resolved += 1
        return resolved

    def _build_critic_prompt(
        self,
        *,
        sim: dict[str, Any],
        failure_tags: list[str],
        allowed_neuts: list[str],
        max_repairs: int,
        lessons: dict[str, Any],
    ) -> str:
        track = sim["track"]
        settings_json = sim["settings_json"]
        region = str(settings_json.get("region", "USA"))
        constraints = (
            f"POWER_POOL strict limits: post-wrap ops <= {self.settings.power_pool.max_ops_post_wrap}, "
            f"unique fields <= {self.settings.power_pool.max_unique_fields}, NO ts_backfill/group_backfill."
            if track == "POWER_POOL"
            else "REGULAR FastExpr: single expression only, no semicolons or assignments."
        )

        lesson_lines: list[str] = []
        for s in lessons.get("strategies", []):
            avg_r = float(s.get("avg_reward") or 0.0)
            lesson_lines.append(
                f"- strategy={s['strategy_tag']}: uses={s['uses']}, wins={s['wins']}, avg_reward={avg_r:+.2f}"
            )
        for ex in lessons.get("best_examples", []):
            lesson_lines.append(
                f"- WINNING EXAMPLE ({ex['strategy_tag']}, reward={float(ex['reward']):+.2f}): "
                f"`{ex['parent_expr']}` -> `{ex['child_expr']}` "
                f"(Sharpe {ex.get('parent_sharpe')}->{ex.get('child_sharpe')}, "
                f"Fitness {ex.get('parent_fitness')}->{ex.get('child_fitness')}, "
                f"TO {ex.get('parent_turnover')}->{ex.get('child_turnover')})"
            )
        for bad in lessons.get("avoid_examples", []):
            lesson_lines.append(
                f"- AVOID ({bad['strategy_tag']}, reward={float(bad['reward']):+.2f}): `{bad['child_expr']}`"
            )
        lessons_block = (
            "\nLearned history from past BRAIN evaluations:\n" + "\n".join(lesson_lines)
            if lesson_lines
            else "\nNo prior resolved episodes for this signature yet."
        )

        return (
            "You are a WorldQuant BRAIN FastExpr quantitative alpha critic.\n"
            f"Track: {track} | Region: {region} | Universe: {settings_json.get('universe')} | "
            f"Neutralization: {settings_json.get('neutralization')} | Decay: {settings_json.get('decay')}\n"
            f"Metrics: Sharpe={sim.get('sharpe')}, Fitness={sim.get('fitness')}, "
            f"Turnover={sim.get('turnover')}, 2Y_Sharpe={sim.get('two_year_sharpe')}\n"
            f"Failed IS checks: {', '.join(failure_tags)}\n"
            f"Expression: {sim['raw_expr']}\n"
            f"Constraints: {constraints}\n"
            f"Valid neutralizations for {region}: {allowed_neuts}\n"
            f"{lessons_block}\n\n"
            "Targeted repair playbook:\n"
            "- HIGH_TURNOVER: lengthen ts_* lookbacks (e.g. 5->20 or 20->60), wrap signal in ts_decay_linear(..., 8..15), or suggest higher decay (8..15).\n"
            "- CONCENTRATED_WEIGHT: apply rank(...) or winsorize(..., std=3) or zscore(...) so weight is spread smoothly cross-sectionally, or avoid raw sparse ratios.\n"
            "- LOW_FITNESS: reduce turnover AND sharpen signal stability via rank/group_rank or ts_zscore.\n"
            "- LOW_2Y_SHARPE: shorten unstable extreme tails with signed_power(..., 0.5) or adjust window/neutralization.\n\n"
            f"Return STRICT JSON ONLY with at most {max_repairs} repairs:\n"
            '{"diagnosis": "<short root cause>", "repairs": ['
            '{"strategy_tag": "<one of ts_decay_wrap|window_extend|rank_winsorize|group_neutralize_adjust|sign_flip|smooth_ratio|decay_or_neut_tune|custom_ollama>", '
            '"expr": "<single valid FastExpr>", "decay": <int 0..20>, "neutralization": "<from valid list>"}'
            "]}"
        )

    @staticmethod
    def _parse_critic_response(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
        cleaned = raw_text.strip()
        m = _JSON_OBJECT_RE.search(cleaned)
        if m:
            cleaned = m.group(0)
        try:
            payload = json.loads(cleaned)
            diag = str(payload.get("diagnosis", "")).strip()
            repairs = payload.get("repairs") or []
            if isinstance(repairs, list):
                return diag, [r for r in repairs if isinstance(r, dict)]
        except Exception:
            pass
        fallback_expr = extract_clean_expression(raw_text)
        if fallback_expr:
            return "text_fallback", [{"strategy_tag": "custom_ollama", "expr": fallback_expr}]
        return "", []

    async def critique_and_enqueue(self, near_misses: list[dict[str, Any]]) -> int:
        """Critique promising failed Stage 3 alphas and enqueue AST-validated Stage 2 repairs."""
        cfg = self.settings.funnel.get("stage3_critic", {})
        if not bool(cfg.get("enabled", True)):
            return 0

        await self.learn_from_outcomes()

        if not near_misses:
            return 0

        max_queued_s2 = int(cfg.get("max_queued_stage2", 60))
        if await self.db.count_queued_simulations(stage=2) >= max_queued_s2:
            return 0

        min_sr_reg = float(cfg.get("min_sharpe_regular", 1.15))
        min_sr_pp = float(cfg.get("min_sharpe_power_pool", 0.90))
        max_critiques = int(cfg.get("max_critiques_per_cycle", 2))
        max_repairs = int(cfg.get("max_repairs_per_alpha", 2))

        s3_cfg = self.settings.funnel.get("stage3", {})
        neuts_by_region = s3_cfg.get("neutralizations_by_region") or {}
        themes_by_id = {t["theme_id"]: t for t in await self.db.list_themes()}

        # Deduplicate across sweep siblings so we critique best representative per expression once
        best_by_expr: dict[tuple[str, str], dict[str, Any]] = {}
        for sim in near_misses:
            sharpe = float(sim.get("sharpe") or 0.0)
            track = str(sim["track"])
            floor = min_sr_pp if track == "POWER_POOL" else min_sr_reg
            if sharpe < floor:
                continue
            region = str(sim["settings_json"]["region"]).upper()
            key = (str(sim["canonical_abs_hash"]), region)
            prev = best_by_expr.get(key)
            if prev is None or sharpe > float(prev.get("sharpe") or 0.0):
                best_by_expr[key] = sim

        ranked = sorted(
            best_by_expr.values(),
            key=lambda s: float(s.get("sharpe") or 0.0),
            reverse=True,
        )

        enqueued_total = 0
        critiqued = 0
        for sim in ranked:
            if critiqued >= max_critiques:
                break
            sim_id = sim["sim_id"]
            track = str(sim["track"])
            settings_json = dict(sim["settings_json"])
            region = str(settings_json["region"]).upper()

            if await self.db.has_critic_episode_for_sim_or_expr(
                sim_id, parent_expr=sim["raw_expr"], region=region
            ):
                continue

            failure_tags = extract_actionable_failures(
                sim.get("is_checks_json") or [],
                sharpe=sim.get("sharpe"),
                fitness=sim.get("fitness"),
                turnover=sim.get("turnover"),
                two_year_sharpe=sim.get("two_year_sharpe"),
                track=track,
            )
            if not failure_tags:
                continue
            failure_sig = "+".join(failure_tags)

            default_neuts = (
                ["COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET", "STATISTICAL"]
                if region in ("ASI", "EUR", "GLB")
                else ["SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET", "STATISTICAL"]
            )
            allowed_neuts = list(neuts_by_region.get(region, default_neuts))
            req_n = (
                (themes_by_id.get(sim.get("theme_id")) or {}).get("required_neutralization")
                if track == "POWER_POOL" and sim.get("theme_id")
                else None
            )
            if req_n:
                allowed_neuts = [str(req_n)]

            lessons = await self.db.get_critic_lessons(
                failure_signature=failure_sig,
                track=track,
                region=region,
            )
            prompt = self._build_critic_prompt(
                sim=sim,
                failure_tags=failure_tags,
                allowed_neuts=allowed_neuts,
                max_repairs=max_repairs,
                lessons=lessons,
            )

            try:
                data = await self.ollama.chat(
                    prompt,
                    temperature=self.ollama.repair_temperature,
                    response_format="json",
                )
                raw_reply = str((data.get("message") or {}).get("content", ""))
            except Exception:
                continue

            critiqued += 1
            diagnosis, repairs = self._parse_critic_response(raw_reply)
            parent_failed_count = len(failure_tags)

            for item in repairs[:max_repairs]:
                cand_expr_raw = str(item.get("expr", "")).strip()
                clean_expr = extract_clean_expression(cand_expr_raw)
                if not clean_expr:
                    continue

                rep = self.validator.validate(clean_expr, track=track, stage=2)
                if not rep.valid:
                    continue

                new_settings = dict(settings_json)
                if "decay" in item and item["decay"] is not None:
                    try:
                        new_settings["decay"] = max(0, min(30, int(item["decay"])))
                    except (TypeError, ValueError):
                        pass
                req_neut = str(item.get("neutralization") or "").upper()
                if req_neut and req_neut in allowed_neuts:
                    new_settings["neutralization"] = req_neut

                canon = canonicalize(clean_expr)
                s_hash = compute_settings_hash(new_settings)
                if (
                    canon.canonical_abs_hash == sim["canonical_abs_hash"]
                    and canon.sign_bit == int(sim["sign_bit"])
                    and s_hash == sim["settings_hash"]
                ):
                    continue

                child_id = await self.db.enqueue_simulation(
                    {
                        "blueprint_id": sim.get("blueprint_id"),
                        "parent_sim_id": sim_id,
                        "track": track,
                        "stage": 2,
                        "theme_id": sim.get("theme_id"),
                        "raw_expr": clean_expr,
                        "canonical_abs_hash": canon.canonical_abs_hash,
                        "sign_bit": canon.sign_bit,
                        "settings_hash": s_hash,
                        "settings_json": new_settings,
                        "op_count_post_wrap": rep.op_count_post_wrap,
                        "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
                        "ga_generation": int(sim.get("ga_generation", 0)) + 1,
                    }
                )
                if child_id is None:
                    continue

                tag = str(item.get("strategy_tag") or "custom_ollama")
                if tag not in _VALID_STRATEGY_TAGS:
                    tag = "custom_ollama"
                await self.db.record_critic_episode(
                    {
                        "parent_sim_id": sim_id,
                        "child_sim_id": child_id,
                        "track": track,
                        "region": region,
                        "failure_signature": failure_sig,
                        "strategy_tag": tag,
                        "diagnosis": diagnosis,
                        "parent_expr": sim["raw_expr"],
                        "child_expr": clean_expr,
                        "parent_sharpe": sim.get("sharpe"),
                        "parent_fitness": sim.get("fitness"),
                        "parent_turnover": sim.get("turnover"),
                        "parent_failed_count": parent_failed_count,
                    }
                )
                enqueued_total += 1

        return enqueued_total
