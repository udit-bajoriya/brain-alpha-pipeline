"""Canonical AST normalization, sign-bit extraction, and deduplication hashing (FIX-02)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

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

_COMMUTATIVE_OPS = {"+", "*", "==", "!=", "&&", "||"}
_IDEMPOTENT_SINGLE_ARG_CALLS = {"rank", "zscore"}


@dataclass(frozen=True)
class CanonicalResult:
    canonical_abs_expr: str
    canonical_abs_hash: str
    sign_bit: int  # +1 or -1
    signed_expr: str


def _canonical_number(node: NumberNode) -> NumberNode:
    val = node.value
    if float(val).is_integer():
        raw = str(int(val))
        return NumberNode(float(int(val)), raw)
    raw = format(val, ".12g")
    return NumberNode(val, raw)


def _flatten_commutative(op: str, node: ASTNode) -> list[ASTNode]:
    if isinstance(node, BinaryOpNode) and node.op == op:
        return _flatten_commutative(op, node.left) + _flatten_commutative(op, node.right)
    return [node]


def _rebuild_commutative(op: str, items: list[ASTNode]) -> ASTNode:
    items_sorted = sorted(items, key=to_expr)
    acc = items_sorted[0]
    for item in items_sorted[1:]:
        acc = BinaryOpNode(op, acc, item)
    return acc


def _canonicalize_inner(node: ASTNode) -> ASTNode:
    """Canonicalize inner expressions without extracting top-level sign outside non-linear funcs."""
    c_node, sign = _canonicalize_signed(node)
    if sign == -1:
        if isinstance(c_node, BinaryOpNode) and c_node.op == "-":
            # Absorb inner negation cleanly: -(A - B) -> B - A
            return BinaryOpNode("-", c_node.right, c_node.left)
        return UnaryOpNode("-", c_node)
    return c_node


def _canonicalize_signed(node: ASTNode) -> tuple[ASTNode, int]:
    """Return (abs_node, sign_bit) preserving expr == sign_bit * abs_node."""
    if isinstance(node, NumberNode):
        num = _canonical_number(node)
        if num.value < 0:
            return NumberNode(abs(num.value), num.raw.lstrip("-")), -1
        return num, 1

    if isinstance(node, IdentifierNode):
        return node, 1

    if isinstance(node, UnaryOpNode):
        if node.op == "+":
            return _canonicalize_signed(node.operand)
        if node.op == "-":
            inner, s = _canonicalize_signed(node.operand)
            return inner, -s
        # Logical NOT '!'
        return UnaryOpNode("!", _canonicalize_inner(node.operand)), 1

    if isinstance(node, BinaryOpNode):
        op = node.op
        if op == "-":
            c_left, s_left = _canonicalize_signed(node.left)
            c_right, s_right = _canonicalize_signed(node.right)
            if s_left == 1 and s_right == 1:
                ls, rs = to_expr(c_left), to_expr(c_right)
                if ls > rs:
                    return BinaryOpNode("-", c_right, c_left), -1
                return BinaryOpNode("-", c_left, c_right), 1
            if s_left == -1 and s_right == -1:
                # (-L) - (-R) = R - L
                ls, rs = to_expr(c_left), to_expr(c_right)
                if rs > ls:
                    return BinaryOpNode("-", c_left, c_right), -1
                return BinaryOpNode("-", c_right, c_left), 1
            if s_left == -1 and s_right == 1:
                # (-L) - R = -(L + R)
                parts = _flatten_commutative("+", c_left) + _flatten_commutative("+", c_right)
                return _rebuild_commutative("+", parts), -1
            # s_left == 1 and s_right == -1 -> L - (-R) = L + R
            parts = _flatten_commutative("+", c_left) + _flatten_commutative("+", c_right)
            return _rebuild_commutative("+", parts), 1

        if op in ("*", "/"):
            c_left, s_left = _canonicalize_signed(node.left)
            c_right, s_right = _canonicalize_signed(node.right)
            sign = s_left * s_right
            if op == "*":
                parts = _flatten_commutative("*", c_left) + _flatten_commutative("*", c_right)
                return _rebuild_commutative("*", parts), sign
            return BinaryOpNode("/", c_left, c_right), sign

        if op == "+":
            c_left, s_left = _canonicalize_signed(node.left)
            c_right, s_right = _canonicalize_signed(node.right)
            if s_left == -1 and s_right == -1:
                parts = _flatten_commutative("+", c_left) + _flatten_commutative("+", c_right)
                return _rebuild_commutative("+", parts), -1
            if s_left == 1 and s_right == -1:
                ls, rs = to_expr(c_left), to_expr(c_right)
                if ls > rs:
                    return BinaryOpNode("-", c_right, c_left), -1
                return BinaryOpNode("-", c_left, c_right), 1
            if s_left == -1 and s_right == 1:
                ls, rs = to_expr(c_left), to_expr(c_right)
                if rs > ls:
                    return BinaryOpNode("-", c_left, c_right), -1
                return BinaryOpNode("-", c_right, c_left), 1
            parts = _flatten_commutative("+", c_left) + _flatten_commutative("+", c_right)
            return _rebuild_commutative("+", parts), 1

        if op in _COMMUTATIVE_OPS:
            c_left = _canonicalize_inner(node.left)
            c_right = _canonicalize_inner(node.right)
            parts = _flatten_commutative(op, c_left) + _flatten_commutative(op, c_right)
            return _rebuild_commutative(op, parts), 1

        return BinaryOpNode(op, _canonicalize_inner(node.left), _canonicalize_inner(node.right)), 1

    if isinstance(node, CallNode):
        c_args = tuple(_canonicalize_inner(a) for a in node.args)
        c_kwargs = tuple(
            sorted(((k, _canonicalize_inner(v)) for k, v in node.kwargs), key=lambda kv: kv[0])
        )
        # Collapse idempotent cross-sectional wrappers: rank(rank(x)) -> rank(x)
        if (
            node.name in _IDEMPOTENT_SINGLE_ARG_CALLS
            and len(c_args) == 1
            and not c_kwargs
            and isinstance(c_args[0], CallNode)
            and c_args[0].name == node.name
            and not c_args[0].kwargs
        ):
            return c_args[0], 1
        return CallNode(node.name, c_args, c_kwargs), 1

    raise TypeError(f"Unsupported AST node: {type(node)}")


def canonicalize(expr: str) -> CanonicalResult:
    node = parse_expr(expr)
    abs_node, sign_bit = _canonicalize_signed(node)
    abs_expr = to_expr(abs_node)
    abs_hash = hashlib.sha256(abs_expr.encode("utf-8")).hexdigest()
    if sign_bit == -1:
        if isinstance(abs_node, BinaryOpNode) and abs_node.op == "-":
            signed_expr = to_expr(BinaryOpNode("-", abs_node.right, abs_node.left))
        elif isinstance(abs_node, BinaryOpNode):
            signed_expr = f"-({abs_expr})"
        else:
            signed_expr = f"-{abs_expr}"
    else:
        signed_expr = abs_expr
    return CanonicalResult(
        canonical_abs_expr=abs_expr,
        canonical_abs_hash=abs_hash,
        sign_bit=sign_bit,
        signed_expr=signed_expr,
    )


def can_absorb_sign(expr: str) -> bool:
    """Return True if negating expr does not add a new FastExpr operator."""
    node = parse_expr(expr)
    if isinstance(node, UnaryOpNode) and node.op == "-":
        return True
    if isinstance(node, BinaryOpNode) and node.op == "-":
        return True
    return False


def negate_expr_preserving_budget(expr: str) -> str:
    """Negate an expression using sign-absorption when possible (FIX-02)."""
    node = parse_expr(expr)
    if isinstance(node, UnaryOpNode) and node.op == "-":
        return to_expr(node.operand)
    if isinstance(node, BinaryOpNode) and node.op == "-":
        return to_expr(BinaryOpNode("-", node.right, node.left))
    if isinstance(node, BinaryOpNode):
        return f"-({to_expr(node)})"
    return f"-{to_expr(node)}"


def compute_settings_hash(settings_json: dict[str, Any]) -> str:
    normalized = json.dumps(settings_json, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
