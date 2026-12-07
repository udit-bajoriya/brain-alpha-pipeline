"""Budget-preserving structural decorrelator for high-Sharpe near-misses."""

from __future__ import annotations

from typing import Any

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.parser import (
    ASTNode,
    CallNode,
    IdentifierNode,
    NumberNode,
    parse_expr,
    to_expr,
)
from src.ast_engine.validator import FastExprValidator
from src.db.postgres import Database
from src.llm.ollama_client import OllamaClient


_OP_SWAPS = {
    "rank": "zscore",
    "zscore": "rank",
    "ts_rank": "ts_zscore",
    "ts_zscore": "ts_rank",
    "ts_mean": "ts_decay_linear",
    "ts_decay_linear": "ts_mean",
}

_GROUP_SWAPS = {
    "subindustry": "industry",
    "industry": "sector",
    "sector": "subindustry",
}


def deterministic_decorrelation_rewrites(expr: str) -> list[str]:
    """Generate budget-preserving AST rewrites (<= same op count)."""
    try:
        ast = parse_expr(expr)
    except Exception:
        return []

    rewrites: list[str] = []

    def _swap_ops(node: ASTNode) -> ASTNode:
        if isinstance(node, CallNode):
            new_name = _OP_SWAPS.get(node.name, node.name)
            return CallNode(new_name, tuple(_swap_ops(a) for a in node.args), node.kwargs)
        return node

    cand1 = to_expr(_swap_ops(ast))
    if cand1 != expr:
        rewrites.append(cand1)

    def _swap_groups_and_windows(node: ASTNode) -> ASTNode:
        if isinstance(node, IdentifierNode) and node.name in _GROUP_SWAPS:
            return IdentifierNode(_GROUP_SWAPS[node.name])
        if isinstance(node, CallNode):
            args = [_swap_groups_and_windows(a) for a in node.args]
            if node.name in ("ts_rank", "ts_zscore", "ts_mean", "ts_delta") and len(args) >= 2:
                if isinstance(args[1], NumberNode):
                    new_w = max(5, int(round(args[1].value * 2)))
                    args[1] = NumberNode(float(new_w), str(new_w))
            return CallNode(node.name, tuple(args), node.kwargs)
        return node

    cand2 = to_expr(_swap_groups_and_windows(ast))
    if cand2 != expr and cand2 not in rewrites:
        rewrites.append(cand2)

    # Regular-only orthogonal residualization rewrite
    rewrites.append(f"rank(ts_regression({expr}, returns, 60, rettype=0))")
    return rewrites


class Decorrelator:
    """Rewrites correlated high-Sharpe near-misses while honoring Power Pool operator budgets."""

    def __init__(
        self,
        db: Database,
        validator: FastExprValidator,
        ollama: OllamaClient | None = None,
    ) -> None:
        self.db = db
        self.validator = validator
        self.ollama = ollama

    def validate_rewrite(self, expr: str, *, track: str) -> bool:
        return self.validator.validate(expr, track=track, stage=2).valid

    async def decorrelate_near_miss(
        self,
        sim: dict[str, Any],
        *,
        use_ollama: bool = True,
    ) -> int:
        track = sim["track"]
        candidates = deterministic_decorrelation_rewrites(sim["raw_expr"])

        if use_ollama and self.ollama is not None:
            mutated = await self.ollama.mutate_expression(
                sim["raw_expr"],
                f"Decorrelate while keeping track={track} operator/field constraints",
            )
            if mutated:
                candidates.append(mutated)

        enqueued = 0
        for cand_expr in candidates:
            rep = self.validator.validate(cand_expr, track=track, stage=2)
            if not rep.valid:
                continue
            canon = canonicalize(cand_expr)
            s_json = sim["settings_json"]
            sid = await self.db.enqueue_simulation(
                {
                    "blueprint_id": sim.get("blueprint_id"),
                    "parent_sim_id": sim["sim_id"],
                    "decorrelation_parent_id": sim["sim_id"],
                    "track": track,
                    "stage": 2,
                    "theme_id": sim.get("theme_id"),
                    "raw_expr": cand_expr,
                    "canonical_abs_hash": canon.canonical_abs_hash,
                    "sign_bit": canon.sign_bit,
                    "settings_hash": compute_settings_hash(s_json),
                    "settings_json": s_json,
                    "op_count_post_wrap": rep.op_count_post_wrap,
                    "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
                }
            )
            if sid is not None:
                enqueued += 1
        return enqueued
