"""Normalized BRAIN syntax error memory & deterministic auto-patcher (FIX-10)."""

from __future__ import annotations

import hashlib
import re
from typing import Mapping

from src.db.postgres import Database


_QUOTED_TOKEN_RE = re.compile(r"['\"][^'\"]+['\"]")
_POSITION_RE = re.compile(r"\b(?:line|col|column|pos|position)\s*[:=]?\s*\d+\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WS_RE = re.compile(r"\s+")


def normalize_error_signature(raw_error: str) -> str:
    """Normalize BRAIN error messages by stripping variable literals and positions."""
    cleaned = _POSITION_RE.sub("<POS>", raw_error.strip())
    cleaned = _QUOTED_TOKEN_RE.sub("'<IDENT>'", cleaned)
    cleaned = _NUMBER_RE.sub("<NUM>", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip().lower()
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
    return f"{digest}:{cleaned[:160]}"


def infer_operator_and_field_type(
    expr: str,
    raw_error: str,
    field_types: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    op_match = re.search(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr)
    operator = op_match.group(1) if op_match else "EXPRESSION"

    err_lower = raw_error.lower()
    if "vector" in err_lower or "vec_" in err_lower:
        ftype = "VECTOR"
    elif "group" in err_lower:
        ftype = "GROUP"
    elif field_types:
        vals = {v.upper() for v in field_types.values()}
        ftype = "VECTOR" if "VECTOR" in vals else "MATRIX"
    else:
        ftype = "MATRIX"
    return operator, ftype


class ErrorMemoryStore:
    """Queries and updates normalized syntax rewrite rules in PostgreSQL."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def lookup_rewrite(
        self,
        expr: str,
        raw_error: str,
        field_types: Mapping[str, str] | None = None,
    ) -> str | None:
        op, ftype = infer_operator_and_field_type(expr, raw_error, field_types)
        sig = normalize_error_signature(raw_error)
        return await self.db.lookup_error_rewrite(op, ftype, sig)

    async def record_rewrite(
        self,
        expr: str,
        raw_error: str,
        rewrite_rule: str,
        field_types: Mapping[str, str] | None = None,
    ) -> str:
        op, ftype = infer_operator_and_field_type(expr, raw_error, field_types)
        sig = normalize_error_signature(raw_error)
        await self.db.record_error_rewrite(op, ftype, sig, rewrite_rule)
        return sig
