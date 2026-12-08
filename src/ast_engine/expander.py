"""Deterministic blueprint slot expander with VECTOR wrapping & sparse backfill."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from uuid import UUID

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.parser import (
    ASTNode,
    BinaryOpNode,
    CallNode,
    IdentifierNode,
    UnaryOpNode,
    parse_expr,
    to_expr,
)
from src.ast_engine.validator import FastExprValidator


def prefer_country_wrappers(expr: str) -> str:
    """Replace single-arg rank(X)/zscore(X) with group_rank(X, country)/group_zscore(X, country)."""
    try:
        ast = parse_expr(expr)
    except Exception:
        return expr

    def _walk(node: ASTNode) -> ASTNode:
        if isinstance(node, UnaryOpNode):
            return UnaryOpNode(node.op, _walk(node.operand))
        if isinstance(node, BinaryOpNode):
            return BinaryOpNode(node.op, _walk(node.left), _walk(node.right))
        if isinstance(node, CallNode):
            args = tuple(_walk(a) for a in node.args)
            if node.name in ("rank", "zscore") and len(args) == 1 and not node.kwargs:
                g_name = "group_rank" if node.name == "rank" else "group_zscore"
                return CallNode(g_name, (args[0], IdentifierNode("country")), ())
            return CallNode(node.name, args, node.kwargs)
        return node

    return to_expr(_walk(ast))


@dataclass(frozen=True)
class ExpandedCandidate:
    blueprint_id: UUID | None
    track: str
    stage: int
    theme_id: str | None
    raw_expr: str
    canonical_abs_hash: str
    sign_bit: int
    settings_hash: str
    settings_json: dict[str, Any]
    op_count_post_wrap: int
    unique_field_count_post_wrap: int


class BlueprintExpander:
    """Deterministically expands parameterized FastExpr blueprints into validated sims."""

    def __init__(
        self,
        validator: FastExprValidator,
        simulation_defaults: Mapping[str, Any],
        *,
        sparse_coverage_threshold: float = 0.85,
        backfill_days: int = 60,
        vector_wrapper: str = "vec_avg",
        region_defaults: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.validator = validator
        self.simulation_defaults = dict(simulation_defaults)
        self.sparse_coverage_threshold = sparse_coverage_threshold
        self.backfill_days = backfill_days
        self.vector_wrapper = vector_wrapper
        self.region_defaults = {
            str(k).upper(): dict(v) for k, v in (region_defaults or {}).items()
        }

    def format_field_token(self, field_meta: Mapping[str, Any]) -> str:
        fid = str(field_meta["field_id"])
        ftype = str(field_meta.get("field_type", "MATRIX")).upper()
        cov = field_meta.get("coverage")

        expr = f"{self.vector_wrapper}({fid})" if ftype == "VECTOR" else fid
        if cov is not None and float(cov) < self.sparse_coverage_threshold:
            expr = f"ts_backfill({expr}, {self.backfill_days})"
        return expr

    def expand_blueprint(
        self,
        *,
        blueprint_id: UUID | None,
        track: str,
        template_expr: str,
        region: str,
        universe: str,
        delay: int,
        slots: Mapping[str, Any],
        fields_by_slot: Mapping[str, Sequence[Mapping[str, Any]]],
        theme_id: str | None = None,
        neutralization: str | None = None,
        neutralizations: Sequence[str] | None = None,
        universes: Sequence[str] | None = None,
        decay: int | None = None,
        truncation: float | None = None,
        max_candidates: int = 50,
    ) -> list[ExpandedCandidate]:
        slot_names = list(slots.keys())
        slot_choices: list[list[tuple[str, dict[str, str]]]] = []

        for sname in slot_names:
            spec = slots[sname]
            if isinstance(spec, list):
                slot_choices.append([(str(val), {}) for val in spec])
            else:
                f_list = fields_by_slot.get(sname, [])
                if not f_list:
                    return []
                choices: list[tuple[str, dict[str, str]]] = []
                for fm in f_list:
                    token = self.format_field_token(fm)
                    ftype = str(fm.get("field_type", "MATRIX")).upper()
                    choices.append((token, {str(fm["field_id"]): ftype}))
                slot_choices.append(choices)

        neut_list = list(
            dict.fromkeys(
                neutralizations
                or [neutralization or self.simulation_defaults.get("neutralization", "SUBINDUSTRY")]
            )
        )
        univ_list = list(dict.fromkeys(universes or [universe]))

        results: list[ExpandedCandidate] = []
        seen_hashes: set[tuple[str, int, str]] = set()
        settings_combos: list[tuple[str, dict[str, Any]]] = []

        reg_cfg = self.region_defaults.get(region.upper(), {})
        use_country_wrapper = bool(reg_cfg.get("country_wrapper", region.upper() in ("ASI", "GLB") and bool(self.region_defaults)))
        default_trunc = reg_cfg.get("truncation", self.simulation_defaults.get("truncation", 0.08))
        default_max_trade = reg_cfg.get("maxTrade", self.simulation_defaults.get("maxTrade", "OFF"))

        for univ_val in univ_list:
            for neut_val in neut_list:
                settings_json = {
                    "instrumentType": self.simulation_defaults.get("instrumentType", "EQUITY"),
                    "region": region,
                    "universe": univ_val,
                    "delay": int(delay),
                    "neutralization": neut_val,
                    "decay": int(decay if decay is not None else self.simulation_defaults.get("decay", 4)),
                    "truncation": float(
                        min(float(truncation), float(reg_cfg["truncation"]))
                        if truncation is not None and "truncation" in reg_cfg
                        else (truncation if truncation is not None else default_trunc)
                    ),
                    "pasteurization": self.simulation_defaults.get("pasteurization", "ON"),
                    "nanHandling": self.simulation_defaults.get("nanHandling", "ON"),
                    "unitHandling": self.simulation_defaults.get("unitHandling", "VERIFY"),
                    "maxTrade": default_max_trade,
                    "language": self.simulation_defaults.get("language", "FASTEXPR"),
                    "visualization": bool(self.simulation_defaults.get("visualization", False)),
                }
                settings_combos.append((compute_settings_hash(settings_json), settings_json))

        for combo in itertools.product(*slot_choices):
            mapping: dict[str, str] = {}
            field_types: dict[str, str] = {}
            for sname, (rendered_val, ftypes) in zip(slot_names, combo):
                mapping[sname] = rendered_val
                field_types.update(ftypes)

            # Avoid identical paired field slots like rank(close) - rank(close)
            if "f1" in mapping and "f2" in mapping and mapping["f1"] == mapping["f2"]:
                continue

            raw_expr = template_expr.format(**mapping)
            if use_country_wrapper:
                raw_expr = prefer_country_wrappers(raw_expr)
            report = self.validator.validate(
                raw_expr,
                track=track,
                stage=1,
                field_types=field_types,
            )
            if not report.valid:
                continue

            canon = canonicalize(raw_expr)
            for settings_hash, settings_json in settings_combos:
                if len(results) >= max_candidates:
                    return results
                dedup_key = (canon.canonical_abs_hash, canon.sign_bit, settings_hash)
                if dedup_key in seen_hashes:
                    continue
                seen_hashes.add(dedup_key)

                results.append(
                    ExpandedCandidate(
                        blueprint_id=blueprint_id,
                        track=track,
                        stage=1,
                        theme_id=theme_id,
                        raw_expr=raw_expr,
                        canonical_abs_hash=canon.canonical_abs_hash,
                        sign_bit=canon.sign_bit,
                        settings_hash=settings_hash,
                        settings_json=settings_json,
                        op_count_post_wrap=report.op_count_post_wrap,
                        unique_field_count_post_wrap=report.unique_field_count_post_wrap,
                    )
                )
        return results
