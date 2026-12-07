"""Async WorldQuant BRAIN HTTP client, encrypted cookie store, and Persona auth manager (FIX-03)."""

from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import keyring
from cryptography.fernet import Fernet, InvalidToken

from src.config import PipelineSettings
from src.db.postgres import Database


class PersonaAuthPausedError(RuntimeError):
    """Raised when Persona biometric auth pauses the gateway and requires user action."""

    def __init__(self, biometric_url: str, message: str | None = None) -> None:
        self.biometric_url = biometric_url
        super().__init__(message or f"Persona biometric verification required: {biometric_url}")


class BrainAuthError(RuntimeError):
    """Raised on authentication configuration or fatal credential errors."""


async def send_alerts(settings: PipelineSettings, title: str, message: str) -> None:
    """Trigger non-blocking macOS sound/notification and optional Telegram webhook."""
    if settings.notifications.get("macos_sound_alert", True):
        try:
            subprocess.Popen(
                [
                    "osascript",
                    "-e",
                    f'beep 2\ndisplay notification {json.dumps(message)} with title {json.dumps(title)}',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass

    token_env = settings.notifications.get("telegram_bot_token_env", "TELEGRAM_BOT_TOKEN")
    chat_env = settings.notifications.get("telegram_chat_id_env", "TELEGRAM_CHAT_ID")
    bot_token = os.getenv(token_env, "").strip()
    chat_id = os.getenv(chat_env, "").strip()
    if bot_token and chat_id:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        try:
            async with httpx.AsyncClient(timeout=10.0) as tg_client:
                await tg_client.post(url, json={"chat_id": chat_id, "text": f"{title}\n{message}"})
        except httpx.HTTPError:
            pass


class EncryptedCookieStore:
    """Fernet-encrypted disk cookie persistence backed by macOS Keychain with .env fallback."""

    def __init__(self, path: Path, keychain_service: str) -> None:
        self.path = Path(path)
        self.keychain_service = keychain_service
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _get_or_create_key(self) -> bytes:
        try:
            stored = keyring.get_password(self.keychain_service, "cookie_fernet_key")
            if stored:
                return stored.encode("utf-8")
            generated = Fernet.generate_key().decode("utf-8")
            keyring.set_password(self.keychain_service, "cookie_fernet_key", generated)
            return generated.encode("utf-8")
        except Exception:
            env_key = os.getenv("BRAIN_COOKIE_KEY", "").strip()
            if env_key:
                return env_key.encode("utf-8")
            raise BrainAuthError(
                "Unable to access macOS Keychain for cookie encryption and BRAIN_COOKIE_KEY is unset."
            )

    def save_cookies(self, cookies: httpx.Cookies) -> None:
        key = self._get_or_create_key()
        fernet = Fernet(key)
        serialized = [
            {
                "name": c.name,
                "value": c.value,
                "domain": c.domain,
                "path": c.path,
            }
            for c in cookies.jar
        ]
        token = fernet.encrypt(json.dumps(serialized).encode("utf-8"))
        self.path.write_bytes(token)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def load_cookies(self, target: httpx.Cookies) -> bool:
        if not self.path.exists():
            return False
        try:
            key = self._get_or_create_key()
            fernet = Fernet(key)
            raw = fernet.decrypt(self.path.read_bytes())
            items = json.loads(raw.decode("utf-8"))
        except (InvalidToken, ValueError, OSError, BrainAuthError):
            return False

        for item in items:
            target.set(
                item["name"],
                item["value"],
                domain=item.get("domain") or "",
                path=item.get("path") or "/",
            )
        return len(items) > 0


class BrainAuthManager:
    """Shared async HTTP client with Biometric Circuit-Breaker and rate-limit handling."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.base_url = settings.brain_api.base_url.rstrip("/")
        self._auth_lock = asyncio.Lock()
        self._concurrency_sem = asyncio.Semaphore(settings.brain_api.max_concurrent_sims)
        self._cookie_store = EncryptedCookieStore(
            settings.cookie_store_path, settings.keychain_service
        )
        # Never attach BasicAuth globally on client; only pass on POST /authentication (FIX-03)
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=settings.brain_api.request_timeout_sec,
            transport=transport,
            follow_redirects=False,
        )
        self._cookie_store.load_cookies(self.client.cookies)
        self.state: str = "RUNNING"
        self.last_biometric_url: str | None = None

    async def close(self) -> None:
        await self.client.aclose()

    def _credentials(self) -> tuple[str, str]:
        email = os.getenv("BRAIN_EMAIL", "").strip()
        password = os.getenv("BRAIN_PASSWORD", "").strip()
        if not email or not password:
            raise BrainAuthError("BRAIN_EMAIL and BRAIN_PASSWORD must be set in environment or .env")
        return email, password

    async def _set_gateway_state(
        self, state: str, biometric_url: str | None = None
    ) -> None:
        self.state = state
        self.last_biometric_url = biometric_url
        if self.db is not None:
            await self.db.set_gateway_state(
                "auth_status",
                {
                    "state": state,
                    "biometric_url": biometric_url,
                    "updated_at": time.time(),
                },
            )
            if state == "AUTH_PAUSED":
                await self.db.pause_active_simulations_for_auth()
            elif state == "RUNNING":
                await self.db.resume_auth_paused_simulations()

    async def ensure_authenticated(self) -> None:
        if self.client.cookies:
            check = await self.client.get("/users/self")
            if check.status_code == 200:
                await self._set_gateway_state("RUNNING")
                return
        await self._authenticate_locked(allow_auto_poll=self.settings.brain_api.auto_resume_on_persona)

    async def reauth(self) -> str:
        """Request fresh /authentication Persona URL, auto-open browser, and enter wait loop."""
        await self._authenticate_locked(allow_auto_poll=True)
        return self.state

    async def resume(self) -> bool:
        """Verify session health and resume paused workers/simulations."""
        resp = await self.client.get("/users/self")
        if resp.status_code == 200:
            self._cookie_store.save_cookies(self.client.cookies)
            await self._set_gateway_state("RUNNING")
            return True
        await self._authenticate_locked(allow_auto_poll=self.settings.brain_api.auto_resume_on_persona)
        return self.state == "RUNNING"

    async def _authenticate_locked(self, *, allow_auto_poll: bool) -> None:
        async with self._auth_lock:
            email, password = self._credentials()
            resp = await self.client.post(
                "/authentication",
                auth=httpx.BasicAuth(email, password),
            )
            if resp.status_code == 201:
                self._cookie_store.save_cookies(self.client.cookies)
                await self._set_gateway_state("RUNNING")
                return

            www_auth = resp.headers.get("WWW-Authenticate", "")
            location = resp.headers.get("Location", "")
            if resp.status_code == 401 and "persona" in www_auth.lower() and location:
                biometric_url = urljoin(f"{self.base_url}/authentication", location)
                print(f"\n[BRAIN AUTH] Biometric verification required: {biometric_url}", flush=True)
                await self._set_gateway_state("AUTH_PAUSED", biometric_url=biometric_url)
                if self.settings.brain_api.auto_open_browser:
                    try:
                        webbrowser.open(biometric_url)
                    except Exception:
                        pass
                await send_alerts(
                    self.settings,
                    "WorldQuant BRAIN Persona Auth Required",
                    f"Complete biometric check: {biometric_url}",
                )

                if not allow_auto_poll:
                    raise PersonaAuthPausedError(
                        biometric_url,
                        "Gateway paused (AUTO_RESUME_ON_PERSONA=false). "
                        f"Complete auth and run `brainctl resume` or `brainctl reauth`: {biometric_url}",
                    )

                await self._poll_persona_completion(biometric_url)
                return

            raise BrainAuthError(
                f"Authentication failed with HTTP {resp.status_code}: {resp.text[:300]}"
            )

    async def _poll_persona_completion(self, biometric_url: str) -> None:
        deadline = time.monotonic() + self.settings.brain_api.persona_timeout_sec
        base_interval = self.settings.brain_api.persona_poll_interval_sec
        parsed = urlparse(biometric_url)
        same_host = parsed.netloc == urlparse(self.base_url).netloc

        while time.monotonic() < deadline:
            await asyncio.sleep(base_interval)
            try:
                if same_host:
                    # Only send BRAIN session cookies to BRAIN host, never BasicAuth!
                    poll_resp = await self.client.post(biometric_url)
                else:
                    async with httpx.AsyncClient(timeout=15.0) as ext_client:
                        poll_resp = await ext_client.post(biometric_url)
            except httpx.HTTPError:
                continue

            if "Retry-After" in poll_resp.headers:
                try:
                    await asyncio.sleep(max(0.0, float(poll_resp.headers["Retry-After"])))
                except ValueError:
                    pass

            if poll_resp.status_code in (200, 201, 204):
                self_resp = await self.client.get("/users/self")
                if self_resp.status_code == 200:
                    self._cookie_store.save_cookies(self.client.cookies)
                    await self._set_gateway_state("RUNNING")
                    return

        raise PersonaAuthPausedError(
            biometric_url,
            f"Persona verification timed out after {self.settings.brain_api.persona_timeout_sec:.0f}s. "
            "Run `brainctl reauth` to generate a fresh verification URL.",
        )

    async def request(
        self,
        method: str,
        url_or_path: str,
        *,
        max_retries: int = 5,
        use_concurrency_sem: bool = False,
        **kwargs: Any,
    ) -> httpx.Response:
        target = (
            url_or_path
            if url_or_path.startswith("http")
            else urljoin(f"{self.base_url}/", url_or_path.lstrip("/"))
        )

        async def _send_once() -> httpx.Response:
            if use_concurrency_sem:
                async with self._concurrency_sem:
                    return await self.client.request(method, target, **kwargs)
            return await self.client.request(method, target, **kwargs)

        auth_retried = False
        for attempt in range(max_retries):
            resp = await _send_once()

            if resp.status_code == 401 and not auth_retried:
                auth_retried = True
                await self._authenticate_locked(
                    allow_auto_poll=self.settings.brain_api.auto_resume_on_persona
                )
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == max_retries - 1:
                    return resp
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = 2.0
                else:
                    delay = min(60.0, (2.0**attempt) + random.uniform(0.1, 1.0))
                await asyncio.sleep(delay)
                continue

            return resp
        raise RuntimeError(f"Exhausted retries for {method} {target}")

    async def request_with_202_poll(
        self,
        method: str,
        url_or_path: str,
        **kwargs: Any,
    ) -> httpx.Response:
        """Handle BRAIN async 202 + Location polling and correlation_busy cooldowns (FIX-04)."""
        resp = await self.request(method, url_or_path, **kwargs)
        retries = 0
        max_retries = self.settings.brain_api.correlation_max_retries

        while retries <= max_retries:
            if resp.status_code == 202 or (resp.status_code == 200 and not resp.content):
                loc = resp.headers.get("Location")
                wait_sec = float(
                    resp.headers.get(
                        "Retry-After", self.settings.brain_api.correlation_poll_interval_sec
                    )
                )
                await asyncio.sleep(max(0.2, wait_sec))
                target = urljoin(str(resp.url), loc) if loc else url_or_path
                resp = await self.request("GET", target)
                retries += 1
                continue

            if resp.status_code in (409, 429) and "correlation_busy" in resp.text.lower():
                wait_sec = float(
                    resp.headers.get(
                        "Retry-After", self.settings.brain_api.correlation_cooldown_sec
                    )
                )
                await asyncio.sleep(max(0.5, wait_sec))
                resp = await self.request(method, url_or_path, **kwargs)
                retries += 1
                continue

            return resp

        return resp
