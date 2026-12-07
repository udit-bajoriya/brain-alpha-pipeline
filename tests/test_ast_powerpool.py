"""Unit tests for canonicalizer, Power Pool caps, VECTOR wrapping, and trade_when guard."""

from __future__ import annotations

from uuid import uuid4

from src.ast_engine.canonicalizer import (
    can_absorb_sign,
    canonicalize,
    negate_expr_preserving_budget,
)
from src.ast_engine.expander import BlueprintExpander
from src.ast_engine.parser import FastExprSyntaxError, parse_expr
from src.ast_engine.validator import FastExprValidator


def test_canonicalizer_sign_absorption_and_commutativity() -> None:
    c1 = canonicalize("rank(close) + rank(volume)")
    c2 = canonicalize("rank(volume) + rank(close)")
    assert c1.canonical_abs_hash == c2.canonical_abs_hash
    assert c1.sign_bit == 1 and c2.sign_bit == 1

    # FIX-02: A - B, B - A, and -(A - B) share canonical_abs_hash with opposite sign_bit
    s1 = canonicalize("rank(close) - rank(volume)")
    s2 = canonicalize("rank(volume) - rank(close)")
    s3 = canonicalize("-(rank(close) - rank(volume))")
    assert s1.canonical_abs_hash == s2.canonical_abs_hash == s3.canonical_abs_hash
    assert s1.sign_bit == 1
    assert s2.sign_bit == -1
    assert s3.sign_bit == -1

    # Sign-absorption flip preserves budget
    assert can_absorb_sign("rank(close) - rank(volume)")
    flipped = negate_expr_preserving_budget("rank(close) - rank(volume)")
    assert flipped == "rank(volume) - rank(close)"


def test_multi_statement_semicolon_and_assignment_rejected() -> None:
    try:
        parse_expr("x = rank(close); x + 1")
        raise AssertionError("Expected semicolon multi-statement rejection")
    except FastExprSyntaxError:
        pass

    try:
        parse_expr("x = rank(close)")
        raise AssertionError("Expected top-level assignment rejection")
    except FastExprSyntaxError:
        pass

    # Keyword args inside function calls MUST still parse cleanly
    node = parse_expr("rank(ts_regression(close, returns, 20, rettype=0))")
    assert node is not None


def test_powerpool_post_wrap_caps_and_backfill_exclusion() -> None:
    val = FastExprValidator()

    # 8 ops total (excluding ts_backfill): vec_avg(1), +, *, ts_rank, rank, -, ts_mean, group_neutralize = 8
    expr_8ops = (
        "group_neutralize("
        "rank(ts_rank(ts_backfill(vec_avg(anl_vec), 60), 20) + rank(f2)) - ts_mean(f3, 10), "
        "subindustry)"
    )
    # Count ops: group_neutralize(1), -(2), rank(3), +(4), ts_rank(5), vec_avg(6), rank(7), ts_mean(8) -> 8!
    rep_s2 = val.validate(
        expr_8ops,
        track="POWER_POOL",
        stage=2,
        field_types={"anl_vec": "VECTOR", "f2": "MATRIX", "f3": "MATRIX"},
    )
    assert rep_s2.valid, rep_s2.errors
    assert rep_s2.op_count_post_wrap == 8
    assert rep_s2.unique_field_count_post_wrap == 3

    # Stage 1 rejects 8-op seed (needs headroom for sign-flip)
    rep_s1 = val.validate(
        expr_8ops,
        track="POWER_POOL",
        stage=1,
        field_types={"anl_vec": "VECTOR", "f2": "MATRIX", "f3": "MATRIX"},
    )
    assert not rep_s1.valid

    # 7-op sign-absorbable (A - B) passes Stage 1!
    expr_7op_diff = (
        "rank(ts_rank(vec_avg(anl_vec), 20)) - rank(ts_mean(f2, 10) + f3)"
    )
    # ops: -(1), rank(2), ts_rank(3), vec_avg(4), rank(5), +(6), ts_mean(7) -> 7 ops, sign-absorbable
    rep_7_abs = val.validate(
        expr_7op_diff,
        track="POWER_POOL",
        stage=1,
        field_types={"anl_vec": "VECTOR", "f2": "MATRIX", "f3": "MATRIX"},
    )
    assert rep_7_abs.valid, rep_7_abs.errors

    # Bare VECTOR field without vec_* must fail
    rep_bare_vec = val.validate(
        "rank(anl_vec)",
        track="POWER_POOL",
        stage=1,
        field_types={"anl_vec": "VECTOR"},
    )
    assert not rep_bare_vec.valid


def test_trade_when_guard_rejects_constant_zero_and_minus_one() -> None:
    val = FastExprValidator()

    bad_neg1 = val.validate("trade_when(ts_mean(volume, 20) > adv20, rank(close), -1)")
    assert not bad_neg1.valid

    bad_zero = val.validate("trade_when(ts_mean(volume, 20) > adv20, rank(close), 0)")
    assert not bad_zero.valid

    bad_unsmooth = val.validate("trade_when(volume > adv20, rank(close), !(volume > adv20))")
    assert not bad_unsmooth.valid

    good_tw = val.validate(
        "trade_when(ts_mean(volume, 20) > ts_mean(volume, 60), rank(close), !(ts_mean(volume, 20) > ts_mean(volume, 60)))"
    )
    assert good_tw.valid, good_tw.errors

    good_ifelse = val.validate(
        "if_else(ts_mean(volume, 40) > ts_mean(volume, 120), rank(close), 0)"
    )
    assert good_ifelse.valid, good_ifelse.errors


def test_expander_wraps_vector_and_backfills_sparse_fields() -> None:
    val = FastExprValidator()
    expander = BlueprintExpander(val, simulation_defaults={"decay": 4, "truncation": 0.08})

    fields = {
        "f1": [
            {"field_id": "anl4_vec", "field_type": "VECTOR", "coverage": 0.72},
            {"field_id": "fnd6_ebitda", "field_type": "MATRIX", "coverage": 0.96},
        ]
    }
    cands = expander.expand_blueprint(
        blueprint_id=uuid4(),
        track="POWER_POOL",
        template_expr="group_neutralize(ts_rank({f1}, {d1}), {grp})",
        region="USA",
        universe="TOP3000",
        delay=1,
        slots={"f1": {"types": ["MATRIX", "VECTOR"]}, "d1": [20], "grp": ["subindustry"]},
        fields_by_slot=fields,
    )
    assert len(cands) == 2
    exprs = {c.raw_expr for c in cands}
    assert "group_neutralize(ts_rank(ts_backfill(vec_avg(anl4_vec), 60), 20), subindustry)" in exprs
    assert "group_neutralize(ts_rank(fnd6_ebitda, 20), subindustry)" in exprs
