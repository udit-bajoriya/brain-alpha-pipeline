"""Unit tests for BRAIN gateway auth, multi-sim bisection, child errors, and 202 polling."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import httpx
import pytest

from src.config import PipelineSettings
from src.gateway.brain_client import BrainAuthManager, PersonaAuthPausedError
from src.gateway.multi_sim import MultiSimSubmitter


def _make_sim(expr: str, region: str = "USA", universe: str = "TOP3000", delay: int = 1) -> dict[str, Any]:
    return {
        "sim_id": uuid4(),
        "track": "REGULAR",
        "stage": 1,
        "raw_expr": expr,
        "settings_json": {
            "instrumentType": "EQUITY",
            "region": region,
            "universe": universe,
            "delay": delay,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.08,
            "pasteurization": "ON",
            "nanHandling": "ON",
            "unitHandling": "VERIFY",
            "maxTrade": "OFF",
            "language": "FASTEXPR",
            "visualization": False,
        },
    }


@pytest.mark.asyncio
async def test_multi_sim_bisects_400_and_isolates_single_bad_expr(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_EMAIL", "test@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "secret")
    monkeypatch.setenv("BRAIN_COOKIE_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")

    posted_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/authentication":
            return httpx.Response(201, json={"user": {"id": "u1"}}, headers={"Set-Cookie": "t=abc; Path=/"})
        if request.url.path == "/users/self":
            return httpx.Response(200, json={"id": "u1"})
        if request.url.path == "/simulations" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            items = body if isinstance(body, list) else [body]
            exprs = [i["regular"] for i in items]
            posted_batches.append(exprs)
            if any("BAD_SYNTAX" in e for e in exprs):
                return httpx.Response(400, json={"detail": "Syntax error in expression regular"})
            return httpx.Response(
                201,
                headers={"Location": f"/simulations/batch_{len(posted_batches)}"},
            )
        return httpx.Response(404)

    settings = PipelineSettings(
        data_dir=tmp_path,
        cookie_store_path=tmp_path / "cookies.enc",
    )
    settings.brain_api.max_batch_size = 10
    auth = BrainAuthManager(settings, transport=httpx.MockTransport(handler))
    try:
        await auth.ensure_authenticated()
        submitter = MultiSimSubmitter(auth, max_batch_size=10)

        sims = [_make_sim(f"rank(close + {i})") for i in range(9)]
        sims.insert(4, _make_sim("BAD_SYNTAX(close)"))

        res = await submitter.submit_all(sims)
        assert len(res.submitted) == 9
        assert len(res.syntax_failures) == 1
        assert res.syntax_failures[0].simulation["raw_expr"] == "BAD_SYNTAX(close)"
        assert len(res.requeue_needed) == 0
    finally:
        await auth.close()


@pytest.mark.asyncio
async def test_multi_sim_quota_400_requeues_without_syntax_pollution(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_EMAIL", "test@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "secret")
    monkeypatch.setenv("BRAIN_COOKIE_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/simulations" and request.method == "POST":
            return httpx.Response(400, json={"detail": "Daily simulation quota limit exceeded"})
        return httpx.Response(200, json={})

    settings = PipelineSettings(data_dir=tmp_path, cookie_store_path=tmp_path / "cookies.enc")
    auth = BrainAuthManager(settings, transport=httpx.MockTransport(handler))
    try:
        submitter = MultiSimSubmitter(auth, max_batch_size=5)
        sims = [_make_sim(f"rank(close + {i})") for i in range(4)]
        res = await submitter.submit_all(sims)
        assert len(res.syntax_failures) == 0
        assert len(res.requeue_needed) == 4
    finally:
        await auth.close()


@pytest.mark.asyncio
async def test_persona_relative_url_and_manual_pause_mode(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_EMAIL", "test@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "secret")
    monkeypatch.setenv("BRAIN_COOKIE_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/authentication":
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": "persona",
                    "Location": "/authentication/persona?id=per_123",
                },
            )
        return httpx.Response(401)

    settings = PipelineSettings(data_dir=tmp_path, cookie_store_path=tmp_path / "cookies.enc")
    settings.brain_api.auto_open_browser = False
    settings.brain_api.auto_resume_on_persona = False
    settings.notifications = {"macos_sound_alert": False}

    auth = BrainAuthManager(settings, transport=httpx.MockTransport(handler))
    try:
        try:
            await auth.ensure_authenticated()
            raise AssertionError("Expected PersonaAuthPausedError")
        except PersonaAuthPausedError as exc:
            assert exc.biometric_url == "https://api.worldquantbrain.com/authentication/persona?id=per_123"
            assert auth.state == "AUTH_PAUSED"
    finally:
        await auth.close()


@pytest.mark.asyncio
async def test_202_correlation_polling_and_per_child_errors(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_EMAIL", "test@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "secret")
    monkeypatch.setenv("BRAIN_COOKIE_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")

    corr_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/alphas/A1/correlations/self":
            corr_calls["n"] += 1
            return httpx.Response(
                202,
                headers={"Location": "/alphas/A1/correlations/self/job99", "Retry-After": "0.05"},
            )
        if request.url.path == "/alphas/A1/correlations/self/job99":
            return httpx.Response(200, json={"max": 0.41})
        if request.url.path == "/simulations/parent1":
            return httpx.Response(200, json={"status": "COMPLETE", "children": ["c1", "c2"]})
        if request.url.path == "/simulations/c1":
            return httpx.Response(200, json={"status": "COMPLETE", "alpha": "ALPHA_OK"})
        if request.url.path == "/simulations/c2":
            return httpx.Response(200, json={"status": "ERROR", "message": "Division by zero"})
        return httpx.Response(404)

    settings = PipelineSettings(data_dir=tmp_path, cookie_store_path=tmp_path / "cookies.enc")
    settings.brain_api.correlation_poll_interval_sec = 0.05
    auth = BrainAuthManager(settings, transport=httpx.MockTransport(handler))
    try:
        submitter = MultiSimSubmitter(auth)
        outcomes = await submitter.poll_simulation_or_batch(
            "https://api.worldquantbrain.com/simulations/parent1",
            expected_children=2,
            poll_interval_sec=0.05,
        )
        assert len(outcomes) == 2
        assert outcomes[0]["alpha"] == "ALPHA_OK"
        assert outcomes[1]["status"] == "ERROR"

        corr = await auth.request_with_202_poll("GET", "/alphas/A1/correlations/self")
        assert corr.status_code == 200
        assert corr.json()["max"] == 0.41
    finally:
        await auth.close()
