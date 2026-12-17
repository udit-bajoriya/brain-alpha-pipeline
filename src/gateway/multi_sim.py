"""Multi-sim compatible batch packer, smart HTTP 400 bisection, and async child polling (FIX-04)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import urljoin

import httpx

from src.gateway.brain_client import BrainAuthManager


class BatchSettingsOrQuotaError(RuntimeError):
    """Raised when HTTP 400 reflects settings/quota limits rather than expression syntax."""


@dataclass(frozen=True)
class SyntaxFailure:
    simulation: dict[str, Any]
    error_message: str


@dataclass(frozen=True)
class SubmittedHandle:
    simulation: dict[str, Any]
    progress_url: str
    brain_sim_id: str | None
    batch_id: str | None


@dataclass
class MultiSimSubmissionResult:
    submitted: list[SubmittedHandle]
    syntax_failures: list[SyntaxFailure]
    requeue_needed: list[dict[str, Any]]


def is_non_syntax_batch_400(response: httpx.Response) -> bool:
    """Distinguish settings/quota/tier rejections from expression syntax failures (FIX-04)."""
    text = response.text.lower()
    non_syntax_markers = (
        "quota",
        "daily limit",
        "concurrent",
        "too many simulations",
        "invalid universe",
        "invalid region",
        "invalid neutralization",
        "invalid instrumenttype",
        "tier",
        "not allowed for your account",
    )
    syntax_markers = (
        "syntax",
        "operator",
        "field",
        "expression",
        "regular",
        "parse",
        "expected",
        "unknown",
        "type mismatch",
    )
    has_non_syntax = any(m in text for m in non_syntax_markers)
    has_syntax = any(m in text for m in syntax_markers)
    return has_non_syntax and not has_syntax


def group_compatible_simulations(
    simulations: Sequence[dict[str, Any]],
    max_batch_size: int,
) -> list[list[dict[str, Any]]]:
    """Group simulations by (instrumentType, region, universe, delay) and chunk to batch cap."""
    buckets: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for sim in simulations:
        s = sim["settings_json"]
        key = (
            str(s.get("instrumentType", "EQUITY")),
            str(s["region"]),
            str(s["universe"]),
            int(s["delay"]),
        )
        buckets.setdefault(key, []).append(sim)

    cap = max(1, min(10, int(max_batch_size)))
    batches: list[list[dict[str, Any]]] = []
    for group_items in buckets.values():
        for i in range(0, len(group_items), cap):
            batches.append(group_items[i : i + cap])
    return batches


def build_simulation_payload(sim: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "REGULAR",
        "settings": sim["settings_json"],
        "regular": sim["raw_expr"],
    }


class MultiSimSubmitter:
    """Submits packed batches with bisect-and-fallback and resolves multi-sim children."""

    def __init__(self, auth: BrainAuthManager, max_batch_size: int = 10) -> None:
        self.auth = auth
        self.max_batch_size = max(1, min(10, int(max_batch_size)))

    async def submit_all(self, simulations: Sequence[dict[str, Any]]) -> MultiSimSubmissionResult:
        result = MultiSimSubmissionResult(submitted=[], syntax_failures=[], requeue_needed=[])
        batches = group_compatible_simulations(simulations, self.max_batch_size)
        for batch in batches:
            await self._submit_or_bisect(batch, result)
        return result

    async def _submit_or_bisect(
        self,
        batch: list[dict[str, Any]],
        result: MultiSimSubmissionResult,
    ) -> None:
        if not batch:
            return

        payload: Any = (
            build_simulation_payload(batch[0])
            if len(batch) == 1
            else [build_simulation_payload(s) for s in batch]
        )

        resp = await self.auth.request(
            "POST",
            "/simulations",
            json=payload,
            use_concurrency_sem=True,
        )

        if resp.status_code in (200, 201, 202):
            loc = resp.headers.get("Location")
            if not loc:
                body = resp.json() if resp.content else {}
                loc = body.get("location") or body.get("progress_url") or ""
            progress_url = urljoin(f"{self.auth.base_url}/", loc.lstrip("/")) if loc else ""
            brain_sim_id = progress_url.rstrip("/").split("/")[-1] if progress_url else None
            batch_id = brain_sim_id if len(batch) > 1 else None
            for sim in batch:
                result.submitted.append(
                    SubmittedHandle(
                        simulation=sim,
                        progress_url=progress_url,
                        brain_sim_id=brain_sim_id,
                        batch_id=batch_id,
                    )
                )
            return

        if resp.status_code == 400:
            if is_non_syntax_batch_400(resp):
                result.requeue_needed.extend(batch)
                return

            if len(batch) == 1:
                result.syntax_failures.append(
                    SyntaxFailure(simulation=batch[0], error_message=resp.text[:1000])
                )
                return

            mid = len(batch) // 2
            await self._submit_or_bisect(batch[:mid], result)
            await self._submit_or_bisect(batch[mid:], result)
            return

        # Transient/unexpected non-400 failure: requeue cleanly without killing valid sims
        result.requeue_needed.extend(batch)

    async def poll_simulation_or_batch(
        self,
        progress_url: str,
        *,
        expected_children: int = 1,
        poll_interval_sec: float = 3.0,
        timeout_sec: float = 600.0,
    ) -> list[dict[str, Any]]:
        """Poll a simulation or multi-sim parent URL until COMPLETE/ERROR, returning per-child dicts."""
        deadline = asyncio.get_running_loop().time() + timeout_sec
        while asyncio.get_running_loop().time() < deadline:
            resp = await self.auth.request("GET", progress_url)
            if resp.status_code == 200 and resp.content:
                data = resp.json()
                raw_status = data.get("status")
                if raw_status is None:
                    status = "RUNNING" if "progress" in data and not data.get("alpha") and not data.get("children") else "COMPLETE"
                else:
                    status = str(raw_status).upper()

                if "children" in data and isinstance(data["children"], list) and data["children"]:
                    if status in ("COMPLETE", "WARNING", "DONE", "ERROR", "FAIL", "FAILED"):
                        return await self._collect_children(
                            data["children"],
                            poll_interval_sec=poll_interval_sec,
                            timeout_sec=max(10.0, deadline - asyncio.get_running_loop().time()),
                        )

                if status in ("COMPLETE", "WARNING") and (data.get("alpha") or data.get("children")):
                    return [data]
                if status in ("ERROR", "FAIL", "FAILED"):
                    return [data]

            wait_sec = float(resp.headers.get("Retry-After", poll_interval_sec))
            await asyncio.sleep(max(0.2, wait_sec))

        raise TimeoutError(f"Simulation polling timed out for {progress_url}")

    async def _collect_children(
        self,
        children: list[Any],
        *,
        poll_interval_sec: float,
        timeout_sec: float,
    ) -> list[dict[str, Any]]:
        deadline = asyncio.get_running_loop().time() + timeout_sec

        async def _poll_one(child: Any) -> dict[str, Any]:
            child_url = (
                child
                if isinstance(child, str) and child.startswith("http")
                else f"/simulations/{child}"
                if isinstance(child, str)
                else str(child.get("location") or f"/simulations/{child.get('id')}")
            )
            while asyncio.get_running_loop().time() < deadline:
                resp = await self.auth.request("GET", child_url)
                if resp.status_code == 200 and resp.content:
                    payload = resp.json()
                    status = str(payload.get("status", "COMPLETE")).upper()
                    if status in ("COMPLETE", "WARNING", "ERROR", "FAIL", "FAILED", "CANCELLED"):
                        return payload
                wait_sec = float(resp.headers.get("Retry-After", poll_interval_sec))
                await asyncio.sleep(max(0.2, wait_sec))
            return {"status": "TIMEOUT", "child": child_url}

        return list(await asyncio.gather(*(_poll_one(c) for c in children)))

    async def fetch_alpha_details(self, alpha_id: str) -> dict[str, Any]:
        resp = await self.auth.request("GET", f"/alphas/{alpha_id}")
        resp.raise_for_status()
        return resp.json()

    async def fetch_alpha_pnl(self, alpha_id: str) -> list[Any]:
        resp = await self.auth.request_with_202_poll("GET", f"/alphas/{alpha_id}/recordsets/pnl")
        resp.raise_for_status()
        if not resp.content:
            return []
        return resp.json().get("records", [])
