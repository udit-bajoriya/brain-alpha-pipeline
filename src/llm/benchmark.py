"""20-prompt FastExpr repair & decorrelation bake-off: brain-bonsai vs brain-gemma."""

from __future__ import annotations

import statistics
import subprocess
import time
from dataclasses import dataclass

from src.ast_engine.validator import FastExprValidator
from src.llm.ollama_client import OllamaClient, extract_clean_expression


BAKEOFF_PROMPTS: list[dict[str, str]] = [
    {"mode": "repair", "expr": "rank(ts_mean(close, 20)", "err": "Missing closing parenthesis"},
    {"mode": "repair", "expr": "ts_rank(vec_field, 20)", "err": "VECTOR field vec_field must be wrapped in vec_*"},
    {"mode": "repair", "expr": "group_neutralize(rank(close))", "err": "group_neutralize requires 2 arguments"},
    {"mode": "repair", "expr": "ts_corr(close, volume)", "err": "ts_corr requires 3 arguments"},
    {"mode": "repair", "expr": "trade_when(volume > adv20, rank(close), -1)", "err": "Reject -1 exit; use explicit exit or if_else"},
    {"mode": "repair", "expr": "x = rank(close); ts_mean(x, 10)", "err": "Single-expression only; no semicolons or assignments"},
    {"mode": "repair", "expr": "rank(ts_delta(close, -5))", "err": "Window must be positive integer"},
    {"mode": "repair", "expr": "ts_decay_linear(close, 10, 2, 3)", "err": "Too many arguments for ts_decay_linear"},
    {"mode": "repair", "expr": "rank(close / )", "err": "Unexpected ')' after binary '/'"},
    {"mode": "repair", "expr": "signed_power(close)", "err": "signed_power expects 2 arguments"},
    {"mode": "repair", "expr": "group_rank(close, 20)", "err": "Second argument must be grouping field like subindustry"},
    {"mode": "repair", "expr": "ts_zscore(close, 0)", "err": "Lookback period must be >= 2"},
    {"mode": "repair", "expr": "vec_avg(close) + vec_sum()", "err": "vec_sum requires 1 argument"},
    {"mode": "repair", "expr": "if_else(returns > 0, rank(close))", "err": "if_else requires 3 arguments"},
    {"mode": "mutate", "expr": "rank(ts_delta(close, 20))", "err": "Add subindustry group neutralization while keeping <= 4 ops"},
    {"mode": "mutate", "expr": "group_neutralize(rank(close), subindustry)", "err": "Decorrelate by replacing rank with ts_zscore(close, 20)"},
    {"mode": "mutate", "expr": "rank(ts_mean(volume, 10))", "err": "Rewrite using ts_rank over 60d window"},
    {"mode": "mutate", "expr": "rank(close) - rank(open)", "err": "Normalize difference by ts_std_dev(close, 20)"},
    {"mode": "mutate", "expr": "ts_rank(returns, 20)", "err": "Wrap in group_rank by industry"},
    {"mode": "mutate", "expr": "rank(ts_corr(close, volume, 20))", "err": "Change lookback to 60 and wrap in group_neutralize(..., sector)"},
]


@dataclass(frozen=True)
class ModelBakeoffSummary:
    model: str
    valid_syntax: int
    pp_compliant: int
    total_prompts: int
    median_latency_ms: float
    all_gpu_pct: float | None


async def run_bakeoff(
    client: OllamaClient,
    models: list[str] | None = None,
    *,
    apply_alias: bool = False,
    alias_name: str = "brain-local",
) -> tuple[list[ModelBakeoffSummary], str]:
    target_models = models or ["brain-bonsai", "brain-gemma"]
    validator = FastExprValidator()
    summaries: list[ModelBakeoffSummary] = []

    for model_name in target_models:
        valid_syntax = 0
        pp_ok = 0
        latencies_ms: list[float] = []

        # Warm load first
        await client.warmup(model=model_name)

        for item in BAKEOFF_PROMPTS:
            t0 = time.perf_counter()
            if item["mode"] == "repair":
                expr = await client.repair_expression(item["expr"], item["err"], model=model_name)
            else:
                expr = await client.mutate_expression(item["expr"], item["err"], model=model_name)
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed)

            if expr is not None:
                clean = extract_clean_expression(expr)
                if clean:
                    rep = validator.validate(clean, track="POWER_POOL", stage=2)
                    if rep.valid:
                        valid_syntax += 1
                        pp_ok += 1
                    else:
                        # Check if valid Regular FastExpr syntax
                        reg_rep = validator.validate(clean, track="REGULAR", stage=1)
                        if reg_rep.valid:
                            valid_syntax += 1

        gpu_pct: float | None = None
        for loaded in await client.ps():
            if loaded.get("name", "").startswith(model_name):
                size = float(loaded.get("size") or 0.0)
                vram = float(loaded.get("size_vram") or 0.0)
                if size > 0:
                    gpu_pct = round(100.0 * vram / size, 1)

        summaries.append(
            ModelBakeoffSummary(
                model=model_name,
                valid_syntax=valid_syntax,
                pp_compliant=pp_ok,
                total_prompts=len(BAKEOFF_PROMPTS),
                median_latency_ms=round(statistics.median(latencies_ms), 1),
                all_gpu_pct=gpu_pct,
            )
        )

    winner = max(
        summaries,
        key=lambda s: (s.valid_syntax, s.pp_compliant, -s.median_latency_ms),
    ).model

    if apply_alias:
        subprocess.run(["/usr/local/bin/ollama", "cp", winner, alias_name], check=True)

    return summaries, winner
