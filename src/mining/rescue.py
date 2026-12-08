"""Deterministic Stage 3 Near-Miss Rescue Router for Japan Robustness & Investability Constrained failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.parser import (
    ASTNode,
    BinaryOpNode,
    CallNode,
    IdentifierNode,
    NumberNode,
    UnaryOpNode,
    parse_expr,
    to_expr,
)
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings
from src.db.postgres import Database


_MULTI_COUNTRY_REGIONS = {"ASI", "GLB", "EUR", "AMR"}
_MARKET_BASE_FIELDS = {"close", "open", "high", "low", "volume", "returns", "vwap", "cap", "adv20"}
_ALLOWED_COMPANION_FAILS = {
    "LOW_ASI_JPN_SHARPE",
    "LOW_INVESTABILITY_CONSTRAINED_SHARPE",
    "LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO",
    "LOW_ROBUST_UNIVERSE_RETURNS",
    "PURE_POWER_POOL_THEME",
    "MATCHES_THEMES",
    "REGULAR_SUBMISSION",
    "POWER_POOL_SUBMISSION",
}


@dataclass(frozen=True)
class RescueClassification:
    needs_jpn_rescue: bool
    needs_ic_rescue: bool
    rescue_reason: str | None


def classify_near_miss(
    sim: dict[str, Any],
    *,
    min_sharpe_regular: float = 1.15,
    min_sharpe_power_pool: float = 0.95,
) -> RescueClassification:
    """Flag strong alphas failing only Japan Robustness and/or Investability Constrained."""
    if int(sim.get("rescue_depth") or 0) >= 1:
        return RescueClassification(False, False, None)

    track = str(sim.get("track") or "REGULAR").upper()
    sharpe = float(sim.get("sharpe") or 0.0)
    floor = min_sharpe_power_pool if track == "POWER_POOL" else min_sharpe_regular
    if sharpe < floor:
        return RescueClassification(False, False, None)

    checks = sim.get("is_checks_json") or []
    failed_names = {
        str(c.get("name") or "").upper()
        for c in checks
        if str(c.get("result") or "").upper() == "FAIL"
    }
    if not failed_names:
        return RescueClassification(False, False, None)

    needs_jpn = any("JPN" in name for name in failed_names)
    needs_ic = any("INVESTABILITY_CONSTRAINED" in name for name in failed_names)
    if not needs_jpn and not needs_ic:
        return RescueClassification(False, False, None)

    disqualifiers = {
        name
        for name in failed_names
        if name not in _ALLOWED_COMPANION_FAILS
        and "JPN" not in name
        and "INVESTABILITY_CONSTRAINED" not in name
        and not name.startswith("LOW_ROBUST_UNIVERSE_")
    }
    if disqualifiers:
        return RescueClassification(False, False, None)

    if needs_jpn and needs_ic:
        reason = "JPN_AND_IC"
    elif needs_jpn:
        reason = "JPN_ONLY"
    else:
        reason = "IC_ONLY"
    return RescueClassification(needs_jpn, needs_ic, reason)


def replace_outer_rank_with_country(expr: str) -> str | None:
    """Replace outermost rank(X)/zscore(X) (even under unary '-') with group_rank/group_zscore(..., country)."""
    try:
        ast = parse_expr(expr)
    except Exception:
        return None

    def _swap(node: ASTNode) -> tuple[ASTNode, bool]:
        if isinstance(node, UnaryOpNode):
            inner, ok = _swap(node.operand)
            return UnaryOpNode(node.op, inner), ok
        if isinstance(node, CallNode) and node.name in ("rank", "zscore") and len(node.args) == 1:
            g_name = "group_rank" if node.name == "rank" else "group_zscore"
            return CallNode(g_name, (node.args[0], IdentifierNode("country")), ()), True
        return node, False

    swapped, changed = _swap(ast)
    return to_expr(swapped) if changed else None


def wrap_fields_with_group_backfill(
    expr: str,
    grouping_fields: set[str],
    *,
    days: int = 60,
) -> str | None:
    """Wrap non-market inner fields with group_backfill(field, country, days) at 0 op cost."""
    try:
        ast = parse_expr(expr)
    except Exception:
        return None

    changed = False

    def _walk(node: ASTNode, parent_call: str | None = None) -> ASTNode:
        nonlocal changed
        if isinstance(node, IdentifierNode):
            nm = node.name
            if (
                nm not in grouping_fields
                and nm not in _MARKET_BASE_FIELDS
                and nm.lower() not in {"true", "false", "gaussian", "uniform", "cauchy"}
                and parent_call not in ("group_backfill", "ts_backfill", "vec_avg", "vec_sum")
            ):
                changed = True
                return CallNode(
                    "group_backfill",
                    (node, IdentifierNode("country"), NumberNode(float(days), str(days))),
                    (),
                )
            return node
        if isinstance(node, UnaryOpNode):
            return UnaryOpNode(node.op, _walk(node.operand, parent_call))
        if isinstance(node, BinaryOpNode):
            return BinaryOpNode(node.op, _walk(node.left, parent_call), _walk(node.right, parent_call))
        if isinstance(node, CallNode):
            if node.name == "group_backfill":
                return node
            if node.name in ("vec_avg", "vec_sum") and len(node.args) == 1 and parent_call != "group_backfill":
                changed = True
                return CallNode(
                    "group_backfill",
                    (node, IdentifierNode("country"), NumberNode(float(days), str(days))),
                    (),
                )
            new_args = tuple(_walk(a, node.name) for a in node.args)
            return CallNode(node.name, new_args, node.kwargs)
        return node

    out = _walk(ast)
    return to_expr(out) if changed else None


class Stage3RescueRouter:
    """Deterministic Tier 1 (settings) + Tier 2 (AST) Stage 3 rescue router with 0 LLM tokens."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        validator: FastExprValidator,
    ) -> None:
        self.settings = settings
        self.db = db
        self.validator = validator

    async def _has_adv20(self, region: str, delay: int, universe: str) -> bool:
        try:
            rows = await self.db.query_fields(
                region=region,
                delay=delay,
                universe=universe,
                field_ids=["adv20"],
                limit=1,
            )
            return bool(rows)
        except Exception:
            return False

    def build_rescue_candidates(
        self,
        sim: dict[str, Any],
        classification: RescueClassification,
        *,
        has_adv20: bool = False,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Generate prioritized Tier 1 (settings) then Tier 2 (AST) rescue candidates."""
        cfg = self.settings.funnel.get("stage3_rescue", {})
        truncs = [float(x) for x in cfg.get("ic_truncations", [0.01, 0.02, 0.03])]
        decays = [int(x) for x in cfg.get("ic_decays", [6, 10, 15])]

        base_expr = str(sim["raw_expr"])
        base_settings = dict(sim["settings_json"])
        region = str(base_settings.get("region", "USA")).upper()
        grouping = set(self.settings.power_pool.grouping_fields)
        candidates: list[tuple[str, dict[str, Any]]] = []

        # --- Tier 1: Settings-Only (0 ops, 0 fields, tried first) ---
        if classification.needs_jpn_rescue and region in _MULTI_COUNTRY_REGIONS:
            candidates.append(
                (
                    base_expr,
                    {
                        **base_settings,
                        "neutralization": "COUNTRY",
                        "pasteurization": "ON",
                        "unitHandling": "VERIFY",
                    },
                )
            )

        if classification.needs_ic_rescue:
            for tr, dec in zip(truncs, decays):
                candidates.append(
                    (
                        base_expr,
                        {
                            **base_settings,
                            "maxTrade": "ON",
                            "truncation": tr,
                            "decay": dec,
                        },
                    )
                )

        # --- Combined rescue ---
        if classification.needs_jpn_rescue and classification.needs_ic_rescue:
            outer_country = replace_outer_rank_with_country(base_expr) or f"group_rank({base_expr}, country)"
            candidates.append(
                (
                    outer_country,
                    {
                        **base_settings,
                        "neutralization": "SUBINDUSTRY",
                        "maxTrade": "ON",
                        "truncation": 0.02,
                        "decay": 10,
                    },
                )
            )

        # --- Tier 2: Deterministic AST Rewrites ---
        if classification.needs_jpn_rescue and region in _MULTI_COUNTRY_REGIONS:
            sub_settings = {
                **base_settings,
                "neutralization": "SUBINDUSTRY",
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
            }
            swapped = replace_outer_rank_with_country(base_expr)
            if swapped:
                candidates.append((swapped, sub_settings))
            backfilled = wrap_fields_with_group_backfill(base_expr, grouping, days=60)
            if backfilled:
                candidates.append((backfilled, sub_settings))
            candidates.append((f"group_neutralize({base_expr}, country)", sub_settings))

        if classification.needs_ic_rescue:
            ic_settings = {**base_settings, "maxTrade": "ON", "truncation": 0.02}
            if has_adv20:
                candidates.append((f"({base_expr}) * signed_power(rank(adv20), 0.5)", ic_settings))
                candidates.append((f"({base_expr}) * rank(adv20)", ic_settings))
            candidates.append((f"winsorize({base_expr}, std=3)", ic_settings))
            candidates.append((f"ts_decay_linear({base_expr}, 5)", ic_settings))

        return candidates

    async def rescue_near_misses(self, near_misses: list[dict[str, Any]]) -> int:
        """Enqueue validated Stage 3 rescue sims respecting rescue_depth <= 1 and max_rescue_sims."""
        cfg = self.settings.funnel.get("stage3_rescue", {})
        if not bool(cfg.get("enabled", True)) or not near_misses:
            return 0

        min_sr_reg = float(cfg.get("min_sharpe_regular", 1.15))
        min_sr_pp = float(cfg.get("min_sharpe_power_pool", 0.95))
        max_rescue = int(cfg.get("max_rescue_sims", 6))
        max_depth = int(cfg.get("max_rescue_depth", 1))

        total_enqueued = 0
        adv_cache: dict[tuple[str, int, str], bool] = {}

        for sim in near_misses:
            depth = int(sim.get("rescue_depth") or 0)
            if depth >= max_depth:
                continue

            cls = classify_near_miss(
                sim,
                min_sharpe_regular=min_sr_reg,
                min_sharpe_power_pool=min_sr_pp,
            )
            if cls.rescue_reason is None:
                continue

            s_json = sim["settings_json"]
            region = str(s_json.get("region", "USA")).upper()
            delay = int(s_json.get("delay", 1))
            universe = str(s_json.get("universe", "MINVOL1M"))
            adv_key = (region, delay, universe)
            if cls.needs_ic_rescue and adv_key not in adv_cache:
                adv_cache[adv_key] = await self._has_adv20(region, delay, universe)
            has_adv20 = adv_cache.get(adv_key, False)

            track = str(sim["track"])
            existing_rescues = await self.db.count_rescue_children(sim["sim_id"])
            if existing_rescues >= max_rescue:
                continue

            candidates = self.build_rescue_candidates(sim, cls, has_adv20=has_adv20)
            enqueued_for_parent = existing_rescues

            for cand_expr, cand_settings in candidates:
                if enqueued_for_parent >= max_rescue:
                    break
                rep = self.validator.validate(cand_expr, track=track, stage=3)
                if not rep.valid:
                    continue

                canon = canonicalize(cand_expr)
                s_hash = compute_settings_hash(cand_settings)
                sid = await self.db.enqueue_simulation(
                    {
                        "blueprint_id": sim.get("blueprint_id"),
                        "parent_sim_id": sim["sim_id"],
                        "track": track,
                        "stage": 3,
                        "theme_id": sim.get("theme_id"),
                        "raw_expr": cand_expr,
                        "canonical_abs_hash": canon.canonical_abs_hash,
                        "sign_bit": canon.sign_bit,
                        "settings_hash": s_hash,
                        "settings_json": cand_settings,
                        "op_count_post_wrap": rep.op_count_post_wrap,
                        "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
                        "rescue_depth": depth + 1,
                        "rescue_reason": cls.rescue_reason,
                    }
                )
                if sid is not None:
                    enqueued_for_parent += 1
                    total_enqueued += 1

        return total_enqueued
