"""Automated Power Pool Theme Sync, Canary Verification & Expiry Guard (Item 5)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
import re
from typing import Any

import yaml

from src.config import PipelineSettings
from src.db.postgres import Database
from src.gateway.brain_client import BrainAuthManager, send_alerts
from src.gateway.multi_sim import MultiSimSubmitter


def _parse_iso_date(raw: Any) -> date | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    text = str(raw).strip()[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


_DEFAULT_UNIVERSES: dict[str, str] = {
    "USA": "TOP3000",
    "EUR": "TOP2500",
    "ASI": "MINVOL1M",
    "GLB": "TOP3000",
    "CHN": "TOP2000U",
    "JPN": "TOP1600",
    "AMR": "TOP600",
    "DEU": "TOP3000",
    "GBR": "TOP3000",
}

_REGION_RE = re.compile(r"\b(USA|EUR|ASI|GLB|CHN|JPN|AMR|DEU|GBR)\b")
_DELAY_RE = re.compile(r"(?:\bDelay[\s:-]*|\bD)([01])\b", re.IGNORECASE)


def parse_brain_themes_payload(payload: Any) -> list[dict[str, Any]]:
    """Isolated schema adapter for BRAIN_THEMES_ENDPOINT (/users/self/themes) responses (Item 5).

    Adapt only this function if BRAIN changes field names on its themes endpoint.
    """
    if isinstance(payload, dict):
        raw_items = payload.get("results") or payload.get("themes") or payload.get("data") or []
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raw_items = []

    parsed: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        # Only track Power Pool themes in powerpool_themes when powerPool boolean is present
        if "powerPool" in item and not bool(item.get("powerPool")):
            continue

        theme_id = str(item.get("id") or item.get("theme_id") or "").strip()
        if not theme_id:
            continue

        name = str(item.get("name") or item.get("title") or theme_id)
        req_text = str(item.get("requirements") or "")
        settings_blk = item.get("settings") or {}

        region = item.get("region") or settings_blk.get("region")
        if not region:
            reg_match = _REGION_RE.search(f"{name} {req_text}")
            region = reg_match.group(1) if reg_match else "USA"
        region = str(region).upper()

        delay_val = item.get("delay") if item.get("delay") is not None else settings_blk.get("delay")
        if delay_val is None:
            del_match = _DELAY_RE.search(f"{name} {req_text}")
            delay_val = int(del_match.group(1)) if del_match else 1
        delay = int(delay_val)

        universe = str(
            item.get("universe")
            or settings_blk.get("universe")
            or _DEFAULT_UNIVERSES.get(region, "TOP3000")
        )

        raw_datasets = (
            item.get("eligible_datasets")
            or item.get("datasets")
            or item.get("datasetIds")
            or item.get("recommendedDatasets")
            or []
        )
        if isinstance(raw_datasets, dict):
            datasets = [str(k) for k in raw_datasets.keys()]
        else:
            datasets = [
                str(d["id"]) if isinstance(d, dict) and d.get("id") else str(d)
                for d in raw_datasets
                if d
            ]

        parsed.append(
            {
                "theme_id": theme_id,
                "name": name,
                "region": region,
                "delay": delay,
                "universe": universe,
                "eligible_datasets": datasets,
                "required_neutralization": (
                    item.get("required_neutralization")
                    or item.get("neutralization")
                    or settings_blk.get("neutralization")
                ),
                "start_date": _parse_iso_date(item.get("startDate") or item.get("start_date")),
                "end_date": _parse_iso_date(
                    item.get("endDate") or item.get("end_date") or item.get("expiresAt")
                ),
                "multiplier": float(item.get("multiplier", 1.0)),
                "canary_expr": item.get("canary_expr"),
            }
        )
    return parsed


def load_themes_override(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = raw.get("themes") or []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("theme_id"):
            continue
        out.append(
            {
                "theme_id": str(item["theme_id"]),
                "name": str(item.get("name") or item["theme_id"]),
                "region": str(item.get("region", "USA")),
                "delay": int(item.get("delay", 1)),
                "universe": str(item.get("universe", "TOP3000")),
                "eligible_datasets": [str(d) for d in item.get("eligible_datasets", [])],
                "required_neutralization": item.get("required_neutralization"),
                "start_date": _parse_iso_date(item.get("start_date")),
                "end_date": _parse_iso_date(item.get("end_date")),
                "multiplier": float(item.get("multiplier", 1.0)),
                "canary_expr": item.get("canary_expr"),
            }
        )
    return out


@dataclass(frozen=True)
class ThemeSyncReport:
    discovered: int
    verified_active: int
    expiring_soon: int
    expired: int
    power_pool_paused: bool
    sync_error: str | None = None


class ThemeSyncManager:
    """Syncs Power Pool themes, runs canary verification, and enforces 48h expiry & fail-safe."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        auth: BrainAuthManager,
        submitter: MultiSimSubmitter | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.auth = auth
        self.submitter = submitter or MultiSimSubmitter(
            auth, max_batch_size=settings.brain_api.max_batch_size
        )

    async def should_force_monthly_sync(self, today: date | None = None) -> bool:
        d = today or date.today()
        if not self.settings.theme_sync.force_on_first_of_month or d.day != 1:
            return False
        meta = await self.db.get_gateway_state("theme_sync_meta") or {}
        return meta.get("last_forced_month") != d.strftime("%Y-%m")

    async def sync_themes(self, *, force_canary: bool = False) -> ThemeSyncReport:
        today = date.today()
        override_path = self.settings.project_root / self.settings.theme_sync.themes_override_path
        overrides = load_themes_override(override_path)

        api_themes: list[dict[str, Any]] = []
        sync_error: str | None = None
        try:
            endpoint = self.settings.brain_api.themes_endpoint
            resp = await self.auth.request("GET", endpoint)
            if resp.status_code == 200:
                api_themes = parse_brain_themes_payload(resp.json())
            else:
                sync_error = f"HTTP {resp.status_code} from {endpoint}"
        except Exception as exc:
            sync_error = str(exc)

        # Merge overrides on top of API themes
        merged: dict[str, dict[str, Any]] = {t["theme_id"]: t for t in api_themes}
        for ov in overrides:
            base = merged.get(ov["theme_id"], {})
            merged[ov["theme_id"]] = {**base, **{k: v for k, v in ov.items() if v is not None}}

        if sync_error and not merged:
            await self.db.set_gateway_state(
                "power_pool_track",
                {"paused": True, "reason": f"Theme sync failed: {sync_error}"},
            )
            await send_alerts(
                self.settings,
                "Power Pool Track Paused (Theme Sync Error)",
                f"Regular track continues running. Theme sync error: {sync_error}",
            )
            return ThemeSyncReport(
                discovered=0,
                verified_active=0,
                expiring_soon=0,
                expired=0,
                power_pool_paused=True,
                sync_error=sync_error,
            )

        existing = {t["theme_id"]: t for t in await self.db.list_themes()}
        for tid, t in merged.items():
            prev = existing.get(tid)
            initial_status = (
                prev["status"]
                if prev and prev["status"] in ("VERIFIED_ACTIVE", "EXPIRING_SOON")
                else "DISCOVERED"
            )
            await self.db.upsert_theme({**t, "status": initial_status})

        # Canary verification for DISCOVERED (or forced) themes
        if self.settings.theme_sync.canary_enabled:
            current_rows = await self.db.list_themes(statuses=["DISCOVERED"])
            if force_canary:
                current_rows = await self.db.list_themes(statuses=["DISCOVERED", "VERIFIED_ACTIVE"])
            for row in current_rows:
                # Skip already-expired themes
                if row.get("end_date") and row["end_date"] < today:
                    continue
                override_cfg = merged.get(row["theme_id"], {})
                await self._verify_theme_with_canary(row, canary_expr=override_cfg.get("canary_expr"))

        expiry_counts = await self.db.apply_theme_expiry_guards(
            expiring_hours=self.settings.theme_sync.expiring_soon_hours
        )
        active_themes = await self.db.list_themes(statuses=["VERIFIED_ACTIVE"])
        all_themes = await self.db.list_themes()

        meta = {
            "last_sync_at": datetime.now(timezone.utc).isoformat(),
            "last_forced_month": today.strftime("%Y-%m") if today.day == 1 else (
                (await self.db.get_gateway_state("theme_sync_meta") or {}).get("last_forced_month")
            ),
        }
        await self.db.set_gateway_state("theme_sync_meta", meta)

        if not active_themes:
            reason = sync_error or "0 VERIFIED_ACTIVE Power Pool themes available"
            await self.db.set_gateway_state(
                "power_pool_track", {"paused": True, "reason": reason}
            )
            await send_alerts(
                self.settings,
                "Power Pool Track Paused (No Active Themes)",
                f"Regular track remains active. Reason: {reason}",
            )
            return ThemeSyncReport(
                discovered=len(all_themes),
                verified_active=0,
                expiring_soon=expiry_counts["expiring_soon"],
                expired=expiry_counts["expired"],
                power_pool_paused=True,
                sync_error=sync_error,
            )

        await self.db.set_gateway_state(
            "power_pool_track", {"paused": False, "reason": "VERIFIED_ACTIVE themes available"}
        )
        return ThemeSyncReport(
            discovered=len(all_themes),
            verified_active=len(active_themes),
            expiring_soon=expiry_counts["expiring_soon"],
            expired=expiry_counts["expired"],
            power_pool_paused=False,
            sync_error=sync_error,
        )

    async def _verify_theme_with_canary(
        self,
        theme: dict[str, Any],
        *,
        canary_expr: str | None = None,
    ) -> bool:
        """Run 1 lightweight canary simulation and confirm theme multiplier >= 1.0."""
        datasets = theme.get("eligible_datasets") or []
        fields = await self.db.query_fields(
            region=theme["region"],
            delay=int(theme["delay"]),
            universe=theme["universe"],
            field_types=["MATRIX"],
            dataset_ids=datasets or None,
            limit=1,
        )
        sample_field = fields[0]["field_id"] if fields else "close"
        expr = canary_expr.format(field=sample_field) if canary_expr else f"rank(ts_delta({sample_field}, 20))"

        sim_settings = {
            "instrumentType": self.settings.simulation_defaults.get("instrumentType", "EQUITY"),
            "region": theme["region"],
            "universe": theme["universe"],
            "delay": int(theme["delay"]),
            "neutralization": theme.get("required_neutralization")
            or self.settings.simulation_defaults.get("neutralization", "SUBINDUSTRY"),
            "decay": int(self.settings.simulation_defaults.get("decay", 4)),
            "truncation": float(self.settings.simulation_defaults.get("truncation", 0.08)),
            "pasteurization": self.settings.simulation_defaults.get("pasteurization", "ON"),
            "nanHandling": self.settings.simulation_defaults.get("nanHandling", "ON"),
            "unitHandling": self.settings.simulation_defaults.get("unitHandling", "VERIFY"),
            "maxTrade": self.settings.simulation_defaults.get("maxTrade", "OFF"),
            "language": self.settings.simulation_defaults.get("language", "FASTEXPR"),
            "visualization": False,
        }

        resp = await self.auth.request(
            "POST",
            "/simulations",
            json={"type": "REGULAR", "settings": sim_settings, "regular": expr},
            use_concurrency_sem=True,
        )
        if resp.status_code not in (200, 201, 202):
            await self.db.update_theme_status(theme["theme_id"], "SYNC_ERROR")
            return False

        loc = resp.headers.get("Location") or (resp.json().get("location") if resp.content else "")
        if not loc:
            await self.db.update_theme_status(theme["theme_id"], "SYNC_ERROR")
            return False

        outcomes = await self.submitter.poll_simulation_or_batch(loc, expected_children=1)
        if not outcomes or not outcomes[0].get("alpha"):
            await self.db.update_theme_status(theme["theme_id"], "SYNC_ERROR")
            return False

        alpha = await self.submitter.fetch_alpha_details(str(outcomes[0]["alpha"]))
        returned_themes = alpha.get("themes") or []
        if not returned_themes:
            chk_resp = await self.auth.request_with_202_poll(
                "GET", f"/alphas/{outcomes[0]['alpha']}/check"
            )
            if chk_resp.status_code == 200 and chk_resp.content:
                for chk in (chk_resp.json().get("is") or {}).get("checks", []):
                    if str(chk.get("name", "")).upper() == "MATCHES_THEMES" and isinstance(
                        chk.get("themes"), list
                    ):
                        returned_themes = chk["themes"]
                        break

        min_mult = float(
            self.settings.funnel.get("stage3", {}).get("min_theme_multiplier", 1.0)
        )

        for rt in returned_themes:
            rt_id = str(rt.get("id") or rt.get("theme_id") or "")
            mult = float(rt.get("multiplier", 0.0))
            if (rt_id == theme["theme_id"] or not rt_id) and mult >= min_mult:
                await self.db.update_theme_status(
                    theme["theme_id"],
                    "VERIFIED_ACTIVE",
                    multiplier=mult,
                    last_verified_at=datetime.now(timezone.utc),
                )
                return True

        await self.db.update_theme_status(theme["theme_id"], "DISCOVERED")
        return False
