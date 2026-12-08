"""Post-wrap Power Pool validator, trade_when guard, and syntax verifier (FIX-01, FIX-02)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from src.ast_engine.canonicalizer import can_absorb_sign
from src.ast_engine.parser import (
    ASTNode,
    BinaryOpNode,
    CallNode,
    FastExprSyntaxError,
    IdentifierNode,
    NumberNode,
    UnaryOpNode,
    iter_nodes,
    parse_expr,
)

DEFAULT_OPERATORS_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "operators.json"

_SMOOTHING_TIME_SERIES_OPS = {
    "ts_mean",
    "ts_decay_linear",
    "ts_sum",
    "ts_rank",
    "ts_zscore",
    "ts_std_dev",
    "ts_quantile",
    "ts_scale",
}


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    errors: tuple[str, ...]
    op_count_post_wrap: int
    unique_field_count_post_wrap: int
    non_grouping_fields: tuple[str, ...]
    grouping_fields_used: tuple[str, ...]


class FastExprValidator:
    """Validates FastExpr against BRAIN operator specs, Power Pool caps, and trade_when guards."""

    def __init__(
        self,
        operators_path: Path | None = None,
        *,
        max_ops_post_wrap: int = 8,
        stage1_max_ops_raw: int = 6,
        stage1_max_ops_with_sign_absorption: int = 7,
        max_unique_fields: int = 3,
    ) -> None:
        path = operators_path or DEFAULT_OPERATORS_PATH
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.grouping_fields: set[str] = set(raw.get("grouping_fields", []))
        self.binary_ops: dict[str, dict[str, Any]] = raw.get("binary_operators", {})
        self.unary_ops: dict[str, dict[str, Any]] = raw.get("unary_operators", {})
        self.functions: dict[str, dict[str, Any]] = raw.get("functions", {})
        self.max_ops_post_wrap = max_ops_post_wrap
        self.stage1_max_ops_raw = stage1_max_ops_raw
        self.stage1_max_ops_with_sign_absorption = stage1_max_ops_with_sign_absorption
        self.max_unique_fields = max_unique_fields

    def validate(
        self,
        expr: str,
        *,
        track: str = "REGULAR",
        stage: int = 1,
        field_types: Mapping[str, str] | None = None,
    ) -> ValidationReport:
        errors: list[str] = []
        if re.search(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b", expr):
            errors.append("Scientific notation literals (e.g. 1e-6) are not supported in BRAIN FastExpr")
        try:
            ast = parse_expr(expr)
        except FastExprSyntaxError as exc:
            return ValidationReport(
                valid=False,
                errors=(str(exc),),
                op_count_post_wrap=0,
                unique_field_count_post_wrap=0,
                non_grouping_fields=(),
                grouping_fields_used=(),
            )

        op_count = 0
        non_grouping: set[str] = set()
        grouping_used: set[str] = set()
        known_field_types = {k: v.upper() for k, v in (field_types or {}).items()}

        self._walk_and_check(
            ast,
            parent_call=None,
            errors=errors,
            known_field_types=known_field_types,
            non_grouping=non_grouping,
            grouping_used=grouping_used,
        )

        for node in iter_nodes(ast):
            if isinstance(node, BinaryOpNode):
                meta = self.binary_ops.get(node.op)
                if meta is None:
                    errors.append(f"Unsupported binary operator '{node.op}'")
                elif meta.get("counts_toward_pp_limit", True):
                    op_count += 1
            elif isinstance(node, UnaryOpNode):
                meta = self.unary_ops.get(node.op)
                if meta is None:
                    errors.append(f"Unsupported unary operator '{node.op}'")
                elif meta.get("counts_toward_pp_limit", True):
                    op_count += 1
            elif isinstance(node, CallNode):
                meta = self.functions.get(node.name)
                if meta is None:
                    errors.append(f"Unknown FastExpr function '{node.name}'")
                else:
                    total_args = len(node.args) + len(node.kwargs)
                    if total_args < meta["min_arity"] or total_args > meta["max_arity"]:
                        errors.append(
                            f"Function '{node.name}' arity {total_args} outside "
                            f"[{meta['min_arity']}, {meta['max_arity']}]"
                        )
                    if meta.get("counts_toward_pp_limit", True):
                        op_count += 1

        if track == "POWER_POOL":
            if op_count > self.max_ops_post_wrap:
                errors.append(
                    f"Power Pool operator count {op_count} exceeds post-wrap cap "
                    f"{self.max_ops_post_wrap}"
                )
            elif stage == 1:
                allowed = (
                    self.stage1_max_ops_with_sign_absorption
                    if can_absorb_sign(expr)
                    else self.stage1_max_ops_raw
                )
                if op_count > allowed:
                    errors.append(
                        f"Stage 1 Power Pool seed op count {op_count} exceeds headroom cap "
                        f"{allowed} (raw={self.stage1_max_ops_raw}, "
                        f"sign_absorbable={self.stage1_max_ops_with_sign_absorption})"
                    )

            if len(non_grouping) > self.max_unique_fields:
                errors.append(
                    f"Power Pool non-grouping field count {len(non_grouping)} exceeds "
                    f"cap {self.max_unique_fields}: {sorted(non_grouping)}"
                )

        return ValidationReport(
            valid=len(errors) == 0,
            errors=tuple(errors),
            op_count_post_wrap=op_count,
            unique_field_count_post_wrap=len(non_grouping),
            non_grouping_fields=tuple(sorted(non_grouping)),
            grouping_fields_used=tuple(sorted(grouping_used)),
        )

    def _walk_and_check(
        self,
        node: ASTNode,
        *,
        parent_call: str | None,
        errors: list[str],
        known_field_types: dict[str, str],
        non_grouping: set[str],
        grouping_used: set[str],
    ) -> None:
        if isinstance(node, IdentifierNode):
            name = node.name
            if name in self.grouping_fields:
                grouping_used.add(name)
                return
            if name.lower() in {"true", "false", "gaussian", "uniform", "cauchy"}:
                return
            ftype = known_field_types.get(name)
            if ftype == "GROUP":
                grouping_used.add(name)
                return
            non_grouping.add(name)
            if ftype == "VECTOR":
                fn_meta = self.functions.get(parent_call or "")
                if not (fn_meta and fn_meta.get("requires_vector_input")):
                    errors.append(
                        f"VECTOR field '{name}' must be wrapped directly inside a vec_* operator"
                    )
            return

        if isinstance(node, UnaryOpNode):
            self._walk_and_check(
                node.operand,
                parent_call=None,
                errors=errors,
                known_field_types=known_field_types,
                non_grouping=non_grouping,
                grouping_used=grouping_used,
            )
            return

        if isinstance(node, BinaryOpNode):
            self._walk_and_check(
                node.left,
                parent_call=None,
                errors=errors,
                known_field_types=known_field_types,
                non_grouping=non_grouping,
                grouping_used=grouping_used,
            )
            self._walk_and_check(
                node.right,
                parent_call=None,
                errors=errors,
                known_field_types=known_field_types,
                non_grouping=non_grouping,
                grouping_used=grouping_used,
            )
            return

        if isinstance(node, CallNode):
            if node.name == "trade_when":
                self._validate_trade_when(node, errors)

            for arg in node.args:
                self._walk_and_check(
                    arg,
                    parent_call=node.name,
                    errors=errors,
                    known_field_types=known_field_types,
                    non_grouping=non_grouping,
                    grouping_used=grouping_used,
                )
            for _, kw_val in node.kwargs:
                # Keyword values like driver=gaussian are config symbols, skip field tracking if bare ident
                if not isinstance(kw_val, IdentifierNode):
                    self._walk_and_check(
                        kw_val,
                        parent_call=node.name,
                        errors=errors,
                        known_field_types=known_field_types,
                        non_grouping=non_grouping,
                        grouping_used=grouping_used,
                    )

    def _validate_trade_when(self, node: CallNode, errors: list[str]) -> None:
        """FIX-01: Reject constant <= 0 exit arg (-1 or 0) and require smoothed entry regime."""
        if len(node.args) < 3:
            return
        entry_cond, _, exit_cond = node.args[0], node.args[1], node.args[2]

        const_exit = self._eval_constant_number(exit_cond)
        if const_exit is not None and const_exit <= 0.0:
            errors.append(
                f"trade_when exit_cond={const_exit:g} never triggers an exit (requires exit > 0); "
                "use an explicit exit like !cond / 1 - cond or switch to if_else(cond, alpha, 0)"
            )

        if not self._has_persistent_smoothing(entry_cond):
            errors.append(
                "trade_when entry_cond lacks a persistent smoothed regime filter (e.g., ts_mean/ts_rank >= 10d)"
            )

    @staticmethod
    def _eval_constant_number(node: ASTNode) -> float | None:
        if isinstance(node, NumberNode):
            return node.value
        if isinstance(node, UnaryOpNode) and isinstance(node.operand, NumberNode):
            if node.op == "-":
                return -node.operand.value
            if node.op == "+":
                return node.operand.value
        return None

    @staticmethod
    def _has_persistent_smoothing(node: ASTNode) -> bool:
        for child in iter_nodes(node):
            if isinstance(child, CallNode) and child.name in _SMOOTHING_TIME_SERIES_OPS:
                if len(child.args) >= 2 and isinstance(child.args[1], NumberNode):
                    if child.args[1].value >= 10:
                        return True
        return False
