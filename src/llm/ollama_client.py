"""Async local Ollama client with static num_ctx 4096 and thinking disabled (FIX-12)."""

from __future__ import annotations

import re
from typing import Any

import httpx

from src.ast_engine.parser import FastExprSyntaxError, parse_expr


_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)


def extract_clean_expression(text: str) -> str | None:
    cleaned = text.strip()
    m = _CODE_FENCE_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    # Take first non-empty line if LLM emitted trailing explanation
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None
    candidate = lines[0].rstrip(";").strip()
    try:
        parse_expr(candidate)
        return candidate
    except FastExprSyntaxError:
        return None


class OllamaClient:
    """Calls local Ollama daemon with fixed num_ctx=4096 and think=false."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "brain-local",
        num_ctx: int = 4096,
        think: bool = False,
        repair_temperature: float = 0.2,
        mutation_temperature: float = 0.7,
        timeout_sec: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.think = think
        self.repair_temperature = repair_temperature
        self.mutation_temperature = mutation_temperature
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_sec)

    async def close(self) -> None:
        await self.client.aclose()

    async def chat(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        response_format: str | dict[str, Any] | None = None,
        num_predict: int | None = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "num_ctx": self.num_ctx,
            "temperature": temperature,
        }
        if num_predict is not None:
            options["num_predict"] = int(num_predict)
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": [{"role": "user", "content": prompt}],
            "think": self.think,
            "stream": False,
            "options": options,
        }
        if response_format is not None:
            payload["format"] = response_format
        resp = await self.client.post("/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()

    async def repair_expression(
        self,
        broken_expr: str,
        error_message: str,
        *,
        model: str | None = None,
    ) -> str | None:
        prompt = (
            "Repair the following WorldQuant BRAIN FastExpr expression so it has valid "
            "single-expression syntax (no semicolons, no assignments). Reply with ONLY the fixed expression.\n"
            f"Broken expression: {broken_expr}\n"
            f"BRAIN error: {error_message}\n"
            "Fixed expression:"
        )
        data = await self.chat(prompt, model=model, temperature=self.repair_temperature)
        content = (data.get("message") or {}).get("content", "")
        return extract_clean_expression(content)

    async def mutate_expression(
        self,
        expr: str,
        objective: str,
        *,
        model: str | None = None,
    ) -> str | None:
        prompt = (
            "Mutate the following WorldQuant BRAIN FastExpr expression to satisfy the objective "
            "while keeping it a valid single expression. Reply with ONLY the mutated expression.\n"
            f"Objective: {objective}\n"
            f"Expression: {expr}\n"
            "Mutated expression:"
        )
        data = await self.chat(prompt, model=model, temperature=self.mutation_temperature)
        content = (data.get("message") or {}).get("content", "")
        return extract_clean_expression(content)

    async def ps(self) -> list[dict[str, Any]]:
        resp = await self.client.get("/api/ps")
        resp.raise_for_status()
        return resp.json().get("models", [])

    async def warmup(self, model: str | None = None) -> dict[str, Any]:
        return await self.chat("Reply ONLY with: rank(close)", model=model, temperature=0.0)
