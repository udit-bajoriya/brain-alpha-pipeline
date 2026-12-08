"""Three-stage mining funnel: Stage 1 sign-flip, Stage 2 GA + DSR, Stage 3 sweeps & gates."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Mapping, Sequence
from uuid import UUID

import numpy as np
import pandas as pd

from src.ast_engine.canonicalizer import (
    canonicalize,
    compute_settings_hash,
    negate_expr_preserving_budget,
)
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
from src.db.pnl_store import PnLStore, masked_pearson_corr
from src.db.postgres import Database
from src.learning.stage3_critic import Stage3Critic
from src.llm.ollama_client import OllamaClient


_NORM = NormalDist()

_SOFT_PENALTY_CHECKS = {
    "CONCENTRATED_WEIGHT",
    "LOW_2Y_SHARPE",
    "LONG_SHORT_BALANCE",
}

_STRICT_STAGE3_CHECKS = {
    "LOW_SHARPE",
    "LOW_FITNESS",
    "LOW_TURNOVER",
    "HIGH_TURNOVER",
    "CONCENTRATED_WEIGHT",
    "LOW_SUB_UNIVERSE_SHARPE",
    "LOW_INVESTABILITY_CONSTRAINED_SHARPE",
}

_LOOKBACK_CALLS = {
    "ts_mean",
    "ts_std_dev",
    "ts_rank",
    "ts_delta",
    "ts_delay",
    "ts_sum",
    "ts_min",
    "ts_max",
    "ts_decay_linear",
    "ts_ir",
    "ts_zscore",
    "ts_scale",
    "ts_corr",
    "ts_covariance",
    "ts_regression",
}

_GROUP_CYCLE = ["subindustry", "industry", "sector"]
_CS_WRAPPER_SWAP = {"rank": "zscore", "zscore": "rank"}
_SKELETON_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _expr_skeleton(expr: str) -> str:
    """Normalize lookback/sign/outer rank differences to cluster near-identical siblings."""
    canon = canonicalize(expr).canonical_abs_expr
    s = _SKELETON_NUM_RE.sub("N", canon)
    for prefix in ("rank(", "zscore("):
        if s.startswith(prefix) and s.endswith(")"):
            s = s[len(prefix) : -1]
    return s


def compute_daily_dsr(
    daily_returns: np.ndarray,
    *,
    effective_trials_n: int,
    sharpe_variance_across_trials: float,
    ledger_trial_floor: int = 100,
) -> float:
    """Compute Bailey & Lopez de Prado Deflated Sharpe Ratio in daily return units (FIX-09)."""
    clean = daily_returns[np.isfinite(daily_returns)]
    t = len(clean)
    if t < 30:
        return 0.0
    std = float(np.std(clean, ddof=1))
    if std <= 1e-12:
        return 0.0

    sr_daily = float(np.mean(clean) / std)
    z = (clean - np.mean(clean)) / std
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    n_eff = max(int(effective_trials_n), int(ledger_trial_floor), 2)
    euler_gamma = 0.5772156649015329
    sr_var = max(float(sharpe_variance_across_trials), 1e-8)
    sr0 = math.sqrt(sr_var) * (
        (1.0 - euler_gamma) * _NORM.inv_cdf(1.0 - 1.0 / n_eff)
        + euler_gamma * _NORM.inv_cdf(1.0 - 1.0 / (n_eff * math.e))
    )

    denom_sq = max(1e-9, 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily**2))
    z_stat = (sr_daily - sr0) * math.sqrt(t - 1) / math.sqrt(denom_sq)
    return float(_NORM.cdf(z_stat))


def passes_stage1_filter(metrics: Mapping[str, float | None], cfg: Mapping[str, float]) -> bool:
    sharpe = metrics.get("sharpe")
    turnover = metrics.get("turnover")
    if sharpe is None or turnover is None:
        return False
    return abs(float(sharpe)) >= float(cfg.get("min_abs_sharpe", 0.60)) and float(
        turnover
    ) <= float(cfg.get("max_turnover", 0.85))


def passes_stage3_plateau(
    peak_sharpe: float,
    adjacent_sharpes: Sequence[float],
    *,
    track: str,
    relative_retention: float = 0.78,
    regular_floor: float = 1.58,
    power_pool_floor: float = 1.00,
) -> bool:
    """FIX-09: Relative retention check + track-specific Sharpe floor."""
    floor = power_pool_floor if track == "POWER_POOL" else regular_floor
    min_req = max(floor, peak_sharpe * relative_retention)
    return bool(adjacent_sharpes) and all(s >= min_req for s in adjacent_sharpes)


def compute_calendar_year_pnl_shares(daily_returns: pd.Series) -> dict[str, Any]:
    """Compute per-year PnL sums and max single-year positive PnL concentration."""
    clean = daily_returns.dropna()
    if clean.empty:
        return {"yearly_pnl": {}, "max_year_share": 1.0}
    idx = pd.to_datetime(clean.index)
    by_year = clean.groupby(idx.year).sum()
    yearly_dict = {str(int(yr)): float(val) for yr, val in by_year.items()}
    positive_sum = sum(max(0.0, v) for v in yearly_dict.values())
    total_pnl = sum(yearly_dict.values())
    denom = max(positive_sum, total_pnl, 1e-9)
    max_pos = max((max(0.0, v) for v in yearly_dict.values()), default=0.0)
    return {
        "yearly_pnl": yearly_dict,
        "max_year_share": float(max_pos / denom),
    }


def soft_check_penalty(checks: Sequence[Mapping[str, Any]] | None) -> float:
    if not checks:
        return 0.0
    penalty = 0.0
    for chk in checks:
        name = str(chk.get("name") or "").upper()
        result = str(chk.get("result") or "").upper()
        if name in _SOFT_PENALTY_CHECKS and result in ("FAIL", "WARNING"):
            penalty += 0.10
    return penalty


_IGNORE_IN_PREGATE_CHECKS = {
    "PURE_POWER_POOL_THEME",
    "MATCHES_THEMES",
    "REGULAR_SUBMISSION",
    "POWER_POOL_SUBMISSION",
}


def has_strict_check_failure(checks: Sequence[Mapping[str, Any]] | None) -> bool:
    """Reject any alpha with non-theme/non-quota BRAIN FAIL check (submission blocked)."""
    if not checks:
        return False
    return any(
        str(chk.get("result") or "").upper() == "FAIL"
        and str(chk.get("name") or "").upper() not in _IGNORE_IN_PREGATE_CHECKS
        for chk in checks
    )


# ----------------------------------------------------------------------
# Deterministic AST Mutation & Crossover Operators (Stage 2 GA / Stage 3)
# ----------------------------------------------------------------------


def _collect_replaceable_subtrees(node: ASTNode) -> list[ASTNode]:
    out: list[ASTNode] = []
    if isinstance(node, CallNode) and node.name != "trade_when":
        out.append(node)
        for arg in node.args:
            out.extend(_collect_replaceable_subtrees(arg))
    elif isinstance(node, BinaryOpNode):
        out.append(node)
        out.extend(_collect_replaceable_subtrees(node.left))
        out.extend(_collect_replaceable_subtrees(node.right))
    elif isinstance(node, UnaryOpNode):
        out.extend(_collect_replaceable_subtrees(node.operand))
    return out


def _replace_one_subtree(node: ASTNode, target: ASTNode, replacement: ASTNode) -> tuple[ASTNode, bool]:
    if node == target:
        return replacement, True
    if isinstance(node, UnaryOpNode):
        new_op, done = _replace_one_subtree(node.operand, target, replacement)
        return UnaryOpNode(node.op, new_op), done
    if isinstance(node, BinaryOpNode):
        new_l, done = _replace_one_subtree(node.left, target, replacement)
        if done:
            return BinaryOpNode(node.op, new_l, node.right), True
        new_r, done = _replace_one_subtree(node.right, target, replacement)
        return BinaryOpNode(node.op, node.left, new_r), done
    if isinstance(node, CallNode):
        new_args: list[ASTNode] = []
        done = False
        for arg in node.args:
            if not done:
                na, done = _replace_one_subtree(arg, target, replacement)
                new_args.append(na)
            else:
                new_args.append(arg)
        return CallNode(node.name, tuple(new_args), node.kwargs), done
    return node, False


def crossover_expressions(expr_a: str, expr_b: str, rng: random.Random) -> str | None:
    try:
        ast_a = parse_expr(expr_a)
        ast_b = parse_expr(expr_b)
    except Exception:
        return None
    subs_a = [s for s in _collect_replaceable_subtrees(ast_a) if s != ast_a]
    subs_b = [s for s in _collect_replaceable_subtrees(ast_b) if s != ast_b]
    if not subs_a or not subs_b:
        return None
    target = rng.choice(subs_a)
    donor = rng.choice(subs_b)
    new_ast, replaced = _replace_one_subtree(ast_a, target, donor)
    if not replaced:
        return None
    return to_expr(new_ast)


def perturb_lookbacks(expr: str, factor: float) -> str | None:
    try:
        ast = parse_expr(expr)
    except Exception:
        return None

    changed = False

    def _walk(node: ASTNode) -> ASTNode:
        nonlocal changed
        if isinstance(node, UnaryOpNode):
            return UnaryOpNode(node.op, _walk(node.operand))
        if isinstance(node, BinaryOpNode):
            return BinaryOpNode(node.op, _walk(node.left), _walk(node.right))
        if isinstance(node, CallNode):
            new_args = [_walk(a) for a in node.args]
            if node.name in _LOOKBACK_CALLS:
                # Lookback is arg[2] for ts_corr/ts_covariance/ts_regression, arg[1] otherwise
                lb_idx = 2 if node.name in ("ts_corr", "ts_covariance", "ts_regression") else 1
                if lb_idx < len(new_args) and isinstance(new_args[lb_idx], NumberNode):
                    old_val = int(round(new_args[lb_idx].value))
                    if old_val >= 2:
                        new_val = max(2, int(round(old_val * factor)))
                        if new_val == old_val:
                            new_val = max(2, old_val + (1 if factor > 1.0 else -1))
                        new_args[lb_idx] = NumberNode(float(new_val), str(new_val))
                        changed = True
            return CallNode(node.name, tuple(new_args), node.kwargs)
        return node

    mutated = _walk(ast)
    return to_expr(mutated) if changed else None


def mutate_single_dimension(expr: str, rng: random.Random) -> str | None:
    try:
        ast = parse_expr(expr)
    except Exception:
        return None

    mode = rng.choice(["lookback", "group", "wrapper"])
    if mode == "lookback":
        return perturb_lookbacks(expr, rng.choice([0.75, 1.35]))

    if mode == "group":
        def _swap_grp(node: ASTNode) -> ASTNode:
            if isinstance(node, IdentifierNode) and node.name in _GROUP_CYCLE:
                idx = (_GROUP_CYCLE.index(node.name) + 1) % len(_GROUP_CYCLE)
                return IdentifierNode(_GROUP_CYCLE[idx])
            if isinstance(node, UnaryOpNode):
                return UnaryOpNode(node.op, _swap_grp(node.operand))
            if isinstance(node, BinaryOpNode):
                return BinaryOpNode(node.op, _swap_grp(node.left), _swap_grp(node.right))
            if isinstance(node, CallNode):
                return CallNode(node.name, tuple(_swap_grp(a) for a in node.args), node.kwargs)
            return node

        candidate = to_expr(_swap_grp(ast))
        return candidate if candidate != expr else perturb_lookbacks(expr, 1.25)

    if isinstance(ast, CallNode) and ast.name in _CS_WRAPPER_SWAP:
        return to_expr(CallNode(_CS_WRAPPER_SWAP[ast.name], ast.args, ast.kwargs))
    return perturb_lookbacks(expr, 0.8)


@dataclass(frozen=True)
class FunnelCycleReport:
    stage1_sign_flips_enqueued: int
    stage2_children_enqueued: int
    stage3_sweeps_enqueued: int
    stage3_promoted_to_vault: int
    stage3_critic_repairs_enqueued: int = 0


class FunnelEngine:
    """Drives Stage 1 -> Stage 2 GA/DSR -> Stage 3 sweeps & stability validation."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        pnl_store: PnLStore,
        validator: FastExprValidator,
        ollama: OllamaClient | None = None,
        rng_seed: int = 42,
        critic: Stage3Critic | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.pnl_store = pnl_store
        self.validator = validator
        self.ollama = ollama
        self.rng = random.Random(rng_seed)
        self.critic = critic or (
            Stage3Critic(settings, db, validator, ollama) if ollama is not None else None
        )
        self._last_critic_repairs = 0

    async def run_funnel_cycle(self) -> tuple[FunnelCycleReport, list[dict[str, Any]]]:
        """Process completed sims across Stages 1..3 and return Stage 3 Vault candidates."""
        sign_flips = await self.process_stage1_completions()
        ga_children = await self.run_stage2_generation()
        sweeps = await self.promote_stage2_to_stage3()
        vault_ready = await self.evaluate_stage3_survivors()
        return (
            FunnelCycleReport(
                stage1_sign_flips_enqueued=sign_flips,
                stage2_children_enqueued=ga_children,
                stage3_sweeps_enqueued=sweeps,
                stage3_promoted_to_vault=len(vault_ready),
                stage3_critic_repairs_enqueued=self._last_critic_repairs,
            ),
            vault_ready,
        )

    async def process_stage1_completions(self) -> int:
        s1_cfg = self.settings.funnel.get("stage1", {})
        min_abs = float(s1_cfg.get("min_abs_sharpe", 0.60))
        max_to = float(s1_cfg.get("max_turnover", 0.85))
        rows = await self.db.get_unprocessed_completed_simulations(stage=1, limit=100)

        enqueued_flips = 0
        for sim in rows:
            sharpe = sim.get("sharpe")
            turnover = sim.get("turnover")
            checks = sim.get("is_checks_json") or []
            low_cov = any(
                str(c.get("name", "")).upper() == "LOW_COVERAGE"
                and str(c.get("result", "")).upper() == "FAIL"
                for c in checks
            )

            if (
                sharpe is not None
                and turnover is not None
                and not low_cov
                and float(sharpe) <= -min_abs
                and float(turnover) <= max_to
                and not sim.get("is_sign_flip_child", False)
            ):
                flipped_expr = negate_expr_preserving_budget(sim["raw_expr"])
                rep = self.validator.validate(flipped_expr, track=sim["track"], stage=2)
                if rep.valid:
                    canon = canonicalize(flipped_expr)
                    s_json = sim["settings_json"]
                    sid = await self.db.enqueue_simulation(
                        {
                            "blueprint_id": sim.get("blueprint_id"),
                            "parent_sim_id": sim["sim_id"],
                            "track": sim["track"],
                            "stage": 1,
                            "theme_id": sim.get("theme_id"),
                            "raw_expr": flipped_expr,
                            "canonical_abs_hash": canon.canonical_abs_hash,
                            "sign_bit": canon.sign_bit,
                            "settings_hash": compute_settings_hash(s_json),
                            "settings_json": s_json,
                            "op_count_post_wrap": rep.op_count_post_wrap,
                            "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
                            "is_sign_flip_child": True,
                        }
                    )
                    if sid is not None:
                        enqueued_flips += 1

            await self.db.mark_funnel_processed(sim["sim_id"])
        return enqueued_flips

    async def _select_low_corr_parents(
        self,
        candidates: list[dict[str, Any]],
        *,
        max_parents: int = 8,
        corr_cap: float = 0.70,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        scored = sorted(
            candidates,
            key=lambda s: float(s.get("sharpe") or 0.0)
            - soft_check_penalty(s.get("is_checks_json")),
            reverse=True,
        )

        selected: list[dict[str, Any]] = []
        family_counts: dict[str, int] = {}
        cand_cache: dict[str, pd.DataFrame] = {}

        for sim in scored:
            if len(selected) >= max_parents:
                break
            fam = str(sim.get("template_family") or "unknown")
            if family_counts.get(fam, 0) >= 3:
                continue

            region = str(sim["settings_json"]["region"])
            if region not in cand_cache:
                cand_cache[region] = self.pnl_store.load_region(region, candidate=True)
            df = cand_cache[region]
            aid = sim.get("brain_alpha_id")

            too_similar = False
            if aid and aid in df.columns:
                arr_a = df[aid].to_numpy(dtype="float64")
                for prev in selected:
                    prev_aid = prev.get("brain_alpha_id")
                    if prev_aid and prev_aid in df.columns and prev["settings_json"]["region"] == region:
                        corr, _ = masked_pearson_corr(
                            arr_a,
                            df[prev_aid].to_numpy(dtype="float64"),
                            min_overlap_days=self.pnl_store.min_overlap_days,
                        )
                        if np.isfinite(corr) and abs(corr) >= corr_cap:
                            too_similar = True
                            break
            if too_similar:
                continue

            selected.append(sim)
            family_counts[fam] = family_counts.get(fam, 0) + 1

        return selected

    async def _retired_skeletons(self, track: str) -> set[str]:
        outcomes = await self.db.get_stage3_concept_outcomes(track)
        return {
            _expr_skeleton(expr)
            for expr in (outcomes["vaulted_exprs"] + outcomes["exhausted_exprs"])
        }

    async def run_stage2_generation(self, max_new_children: int = 12) -> int:
        s1_cfg = self.settings.funnel.get("stage1", {})
        min_sharpe = float(s1_cfg.get("min_abs_sharpe", 0.60))
        max_to = float(s1_cfg.get("max_turnover", 0.85))
        pp_paused = bool((await self.db.get_gateway_state("power_pool_track") or {}).get("paused", False))
        tracks: list[str] = []
        if self.settings.regular.enabled:
            tracks.append("REGULAR")
        if self.settings.power_pool.enabled and not pp_paused:
            tracks.append("POWER_POOL")

        enqueued = 0
        for track in tracks:
            retired = await self._retired_skeletons(track)
            raw_pool = await self.db.get_stage_survivors(
                [1, 2], track=track, min_sharpe=min_sharpe, max_turnover=max_to, limit=60
            )
            pool = [s for s in raw_pool if _expr_skeleton(s["raw_expr"]) not in retired]
            parents = await self._select_low_corr_parents(pool, max_parents=8)
            if len(parents) < 2:
                continue

            for idx in range(min(max_new_children, len(parents) * 2)):
                p1 = parents[idx % len(parents)]
                p2 = parents[(idx + 1) % len(parents)]

                # Mix crossover and single-dimension mutation
                if idx % 2 == 0 and p1["sim_id"] != p2["sim_id"]:
                    child_expr = crossover_expressions(p1["raw_expr"], p2["raw_expr"], self.rng)
                else:
                    child_expr = mutate_single_dimension(p1["raw_expr"], self.rng)

                if not child_expr:
                    continue

                rep = self.validator.validate(child_expr, track=track, stage=2)
                if not rep.valid:
                    continue

                canon = canonicalize(child_expr)
                s_json = p1["settings_json"]
                sid = await self.db.enqueue_simulation(
                    {
                        "blueprint_id": p1.get("blueprint_id"),
                        "parent_sim_id": p1["sim_id"],
                        "track": track,
                        "stage": 2,
                        "theme_id": p1.get("theme_id"),
                        "raw_expr": child_expr,
                        "canonical_abs_hash": canon.canonical_abs_hash,
                        "sign_bit": canon.sign_bit,
                        "settings_hash": compute_settings_hash(s_json),
                        "settings_json": s_json,
                        "op_count_post_wrap": rep.op_count_post_wrap,
                        "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
                        "ga_generation": int(p1.get("ga_generation", 0)) + 1,
                    }
                )
                if sid is not None:
                    enqueued += 1
        return enqueued

    async def promote_stage2_to_stage3(self, max_promote: int = 4) -> int:
        s3_cfg = self.settings.funnel.get("stage3", {})
        max_queued_s3 = int(s3_cfg.get("max_queued", 250))
        if await self.db.count_queued_simulations(stage=3) >= max_queued_s3:
            return 0

        s2_cfg = self.settings.funnel.get("stage2", {})
        ann = float(s2_cfg.get("annualization_factor", 252))
        min_dsr = float(s2_cfg.get("min_dsr_prob", 0.95))
        floor_n = int(s2_cfg.get("ledger_trial_floor", 100))

        # Both Stage 1 positive-Sharpe survivors and Stage 2 GA completions can qualify for Stage 3 sweeps
        pp_paused = bool((await self.db.get_gateway_state("power_pool_track") or {}).get("paused", False))
        allowed_tracks: set[str] = set()
        if self.settings.regular.enabled:
            allowed_tracks.add("REGULAR")
        if self.settings.power_pool.enabled and not pp_paused:
            allowed_tracks.add("POWER_POOL")

        s2_rows = [
            r
            for r in await self.db.get_unprocessed_completed_simulations(stage=2, limit=50)
            if r["track"] in allowed_tracks
        ]
        s1_promotable: list[dict[str, Any]] = []
        if "REGULAR" in allowed_tracks:
            s1_promotable.extend(
                await self.db.get_stage_survivors(
                    [1], track="REGULAR", min_sharpe=0.75, max_turnover=0.85, limit=10
                )
            )
        if "POWER_POOL" in allowed_tracks:
            s1_promotable.extend(
                await self.db.get_stage_survivors(
                    [1], track="POWER_POOL", min_sharpe=0.75, max_turnover=0.85, limit=10
                )
            )

        retired_by_track = {
            trk: await self._retired_skeletons(trk) for trk in allowed_tracks
        }

        candidates = sorted(
            s2_rows + [r for r in s1_promotable if r["sim_id"] not in {x["sim_id"] for x in s2_rows}],
            key=lambda r: float(r.get("sharpe") or 0.0),
            reverse=True,
        )
        enqueued_sweeps = 0
        promoted = 0
        seen_skeletons: set[tuple[str, str]] = set()

        for sim in candidates:
            if promoted >= max_promote:
                break
            sharpe = float(sim.get("sharpe") or 0.0)
            if sharpe < 0.60:
                if sim["stage"] == 2:
                    await self.db.mark_funnel_processed(sim["sim_id"], dsr_prob=0.0)
                continue

            track = sim["track"]
            region = str(sim["settings_json"]["region"])
            skel = _expr_skeleton(sim["raw_expr"])
            skel_key = (track, skel)
            if skel in retired_by_track.get(track, set()) or skel_key in seen_skeletons:
                if sim["stage"] == 2:
                    await self.db.mark_funnel_processed(sim["sim_id"])
                continue
            trial_sharpes = await self.db.get_trial_sharpes(track, limit=500)
            daily_trials = [abs(s) / math.sqrt(ann) for s in trial_sharpes]
            sr_var = float(np.var(daily_trials, ddof=1)) if len(daily_trials) > 1 else 0.001
            n_eff = await self.db.count_distinct_trials(track, sim.get("blueprint_id"))

            cand_df = self.pnl_store.load_region(region, candidate=True)
            aid = sim.get("brain_alpha_id")
            if aid and aid in cand_df.columns:
                dsr = compute_daily_dsr(
                    cand_df[aid].to_numpy(dtype="float64"),
                    effective_trials_n=n_eff,
                    sharpe_variance_across_trials=sr_var,
                    ledger_trial_floor=floor_n,
                )
            else:
                dsr = 0.0

            if sim["stage"] == 2:
                await self.db.mark_funnel_processed(sim["sim_id"], dsr_prob=dsr)

            # Promote if DSR meets threshold
            if dsr >= min_dsr:
                seen_skeletons.add(skel_key)
                enqueued_sweeps += await self._enqueue_stage3_sweeps(sim)
                promoted += 1

        return enqueued_sweeps

    async def _enqueue_stage3_sweeps(self, sim: dict[str, Any]) -> int:
        base_settings = dict(sim["settings_json"])
        base_expr = sim["raw_expr"]
        track = sim["track"]
        region = str(base_settings["region"]).upper()
        s3_cfg = self.settings.funnel.get("stage3", {})

        default_neuts = (
            ["COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET", "STATISTICAL", "REVERSION_AND_MOMENTUM", "CROWDING", "FAST", "SLOW", "SLOW_AND_FAST"]
            if region in ("ASI", "EUR", "GLB")
            else ["SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET", "STATISTICAL", "REVERSION_AND_MOMENTUM", "CROWDING", "FAST", "SLOW", "SLOW_AND_FAST"]
        )
        neuts = list((s3_cfg.get("neutralizations_by_region") or {}).get(region, default_neuts))

        if track == "POWER_POOL" and sim.get("theme_id"):
            themes = {t["theme_id"]: t for t in await self.db.list_themes()}
            req_n = (themes.get(sim["theme_id"]) or {}).get("required_neutralization")
            if req_n:
                neuts = [str(req_n)]

        univs = list(
            (s3_cfg.get("universes_by_region") or {}).get(
                region, [str(base_settings["universe"])]
            )
        )

        decays = [0, 4, 8, 12, 15]
        truncations = [0.02, 0.05, 0.08]
        expr_variants = [base_expr]
        for factor in (0.75, 1.25):
            alt = perturb_lookbacks(base_expr, factor)
            if alt and self.validator.validate(alt, track=track, stage=3).valid:
                expr_variants.append(alt)

        enqueued = 0
        # Sweep 1: all valid region neutralizations at base decay, universe & truncation
        for neut in neuts:
            s_json = {**base_settings, "neutralization": neut}
            enqueued += await self._enqueue_stage3_item(sim, base_expr, s_json)

        # Sweep 2: decays at base neutralization & universe
        for dec in decays:
            s_json = {**base_settings, "decay": dec}
            enqueued += await self._enqueue_stage3_item(sim, base_expr, s_json)

        # Sweep 3: all valid region universes at base truncation, plus tight truncations on base universe
        for univ in univs:
            s_json = {**base_settings, "universe": univ}
            enqueued += await self._enqueue_stage3_item(sim, base_expr, s_json)
        for trunc in truncations:
            s_json = {**base_settings, "truncation": trunc}
            enqueued += await self._enqueue_stage3_item(sim, base_expr, s_json)

        # Sweep 4: adjacent lookback variants for Plateau Rule validation
        for alt_expr in expr_variants[1:]:
            enqueued += await self._enqueue_stage3_item(sim, alt_expr, base_settings)

        return enqueued

    async def _enqueue_stage3_item(
        self, parent: dict[str, Any], expr: str, settings_json: dict[str, Any]
    ) -> int:
        rep = self.validator.validate(expr, track=parent["track"], stage=3)
        if not rep.valid:
            return 0
        canon = canonicalize(expr)
        sid = await self.db.enqueue_simulation(
            {
                "blueprint_id": parent.get("blueprint_id"),
                "parent_sim_id": parent["sim_id"],
                "track": parent["track"],
                "stage": 3,
                "theme_id": parent.get("theme_id"),
                "raw_expr": expr,
                "canonical_abs_hash": canon.canonical_abs_hash,
                "sign_bit": canon.sign_bit,
                "settings_hash": compute_settings_hash(settings_json),
                "settings_json": settings_json,
                "op_count_post_wrap": rep.op_count_post_wrap,
                "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
            }
        )
        return 1 if sid is not None else 0

    async def evaluate_stage3_survivors(self) -> list[dict[str, Any]]:
        s3_cfg = self.settings.funnel.get("stage3", {})
        rel_ret = float(s3_cfg.get("relative_plateau_retention", 0.78))
        reg_floor = float(s3_cfg.get("regular_sharpe_floor", 1.58))
        pp_floor = float(s3_cfg.get("power_pool_sharpe_floor", 1.00))
        two_yr_default = float(s3_cfg.get("two_year_ratio_default", 0.70))
        two_yr_low_corr = float(s3_cfg.get("two_year_ratio_low_corr", 0.55))
        low_corr_cutoff = float(s3_cfg.get("low_corr_cutoff", 0.25))
        max_yr_share = float(s3_cfg.get("max_single_year_pnl_share", 0.35))
        min_mult = float(s3_cfg.get("min_theme_multiplier", 1.0))

        rows = await self.db.get_unprocessed_completed_simulations(stage=3, limit=100)
        promoted_to_gate: list[dict[str, Any]] = []
        near_misses: list[dict[str, Any]] = []

        for sim in rows:
            sharpe = float(sim.get("sharpe") or 0.0)
            track = sim["track"]
            floor = pp_floor if track == "POWER_POOL" else reg_floor
            checks = sim.get("is_checks_json") or []

            if sharpe < floor or has_strict_check_failure(checks):
                await self.db.mark_funnel_processed(sim["sim_id"])
                near_misses.append(sim)
                continue

            # 1. Plateau Rule across Stage 3 sweep family
            family_root = sim.get("parent_sim_id") or sim["sim_id"]
            family = await self.db.get_stage3_family_members(family_root)
            adj_expr_sharpes = [
                float(m["sharpe"])
                for m in family
                if m["sim_id"] != sim["sim_id"]
                and m["raw_expr"] != sim["raw_expr"]
                and m.get("sharpe") is not None
            ]
            if adj_expr_sharpes and not passes_stage3_plateau(
                sharpe,
                adj_expr_sharpes,
                track=track,
                relative_retention=rel_ret,
                regular_floor=reg_floor,
                power_pool_floor=pp_floor,
            ):
                await self.db.mark_funnel_processed(sim["sim_id"])
                near_misses.append(sim)
                continue

            # 2. Temporal stability: 2Y Sharpe & <=35% single-year PnL
            region = str(sim["settings_json"]["region"])
            cand_df = self.pnl_store.load_region(region, candidate=True)
            aid = sim.get("brain_alpha_id")
            yearly_stats = None
            if aid and aid in cand_df.columns:
                yearly_stats = compute_calendar_year_pnl_shares(cand_df[aid])
                if yearly_stats["max_year_share"] > max_yr_share:
                    await self.db.mark_funnel_processed(
                        sim["sim_id"], yearly_stats_json=yearly_stats
                    )
                    near_misses.append(sim)
                    continue

            two_yr = sim.get("two_year_sharpe")
            if two_yr is not None:
                # Check against local SC first for relaxed low-corr ratio
                submitted_sc = [
                    s["brain_alpha_id"]
                    for s in await self.db.list_submitted_alphas(region=region, in_sc_pool=True)
                ]
                local_sc = (
                    self.pnl_store.max_local_self_correlation(region, cand_df[aid], submitted_sc)
                    if aid and aid in cand_df.columns and submitted_sc
                    else 0.0
                )
                req_ratio = (
                    two_yr_low_corr
                    if (local_sc is not None and local_sc < low_corr_cutoff)
                    else two_yr_default
                )
                if float(two_yr) < req_ratio * sharpe:
                    await self.db.mark_funnel_processed(
                        sim["sim_id"], yearly_stats_json=yearly_stats
                    )
                    near_misses.append(sim)
                    continue

            # 3. Power Pool theme multiplier check: keep missing-theme winners as THEME_HOLD hints
            if track == "POWER_POOL":
                themes_payload = sim.get("themes_json") or []
                has_valid_theme = any(
                    float(t.get("multiplier", 0.0)) >= min_mult for t in themes_payload
                )
                if not has_valid_theme:
                    sim = {**sim, "_theme_hold_hint": True}

            await self.db.mark_funnel_processed(sim["sim_id"], yearly_stats_json=yearly_stats)
            promoted_to_gate.append(sim)

        self._last_critic_repairs = (
            await self.critic.critique_and_enqueue(near_misses)
            if self.critic is not None
            else 0
        )
        return promoted_to_gate
