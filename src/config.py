"""Configuration loader and typed settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


class BrainApiConfig(BaseModel):
    base_url: str = "https://api.worldquantbrain.com"
    themes_endpoint: str = "/users/self/themes"
    request_timeout_sec: float = 30.0
    max_batch_size: int = 10
    max_concurrent_sims: int = 3
    sim_poll_interval_sec: float = 3.0
    sim_poll_timeout_sec: float = 600.0
    correlation_poll_interval_sec: float = 2.0
    correlation_cooldown_sec: float = 5.0
    correlation_max_retries: int = 10
    auto_open_browser: bool = True
    auto_resume_on_persona: bool = True
    persona_poll_interval_sec: float = 15.0
    persona_timeout_sec: float = 600.0


class PowerPoolConfig(BaseModel):
    enabled: bool = True
    regions: list[str] = Field(default_factory=lambda: ["USA", "EUR", "ASI", "GLB"])
    max_ops_post_wrap: int = 8
    stage1_max_ops_raw: int = 6
    stage1_max_ops_with_sign_absorption: int = 7
    max_unique_fields: int = 3
    excluded_backfill_ops: list[str] = Field(
        default_factory=lambda: ["ts_backfill", "group_backfill"]
    )
    grouping_fields: list[str] = Field(
        default_factory=lambda: [
            "country",
            "industry",
            "subindustry",
            "currency",
            "market",
            "sector",
            "exchange",
        ]
    )
    max_local_sc: float = 0.50
    monthly_pure_quota_cap: int = 15


class RegularTrackConfig(BaseModel):
    enabled: bool = True
    regions: list[str] = Field(default_factory=lambda: ["USA", "EUR", "ASI", "GLB"])
    default_universes: dict[str, str] = Field(
        default_factory=lambda: {
            "USA": "TOP3000",
            "EUR": "TOP2500",
            "ASI": "MINVOL1M",
            "GLB": "TOP3000",
        }
    )
    max_local_sc: float = 0.70


class ThemeSyncConfig(BaseModel):
    schedule_time: str = "07:30"
    expiring_soon_hours: int = 48
    force_on_first_of_month: bool = True
    canary_enabled: bool = True
    themes_override_path: str = "config/themes.yaml"


class LlmConfig(BaseModel):
    ollama_url: str = "http://127.0.0.1:11434"
    model_alias: str = "brain-local"
    candidate_models: list[str] = Field(default_factory=lambda: ["brain-bonsai", "brain-gemma"])
    num_ctx: int = 4096
    think: bool = False
    repair_temperature: float = 0.2
    mutation_temperature: float = 0.7
    request_timeout_sec: float = 120.0
    hydrogen_batch_time: str = "08:00"
    daily_api_token_budget: int = 15000


class PipelineSettings(BaseModel):
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    pnl_dir: Path = PROJECT_ROOT / "data" / "pnl"
    telemetry_dir: Path = PROJECT_ROOT / "data" / "telemetry"
    cookie_store_path: Path = PROJECT_ROOT / "data" / "brain_cookies.enc"
    keychain_service: str = "brain-alpha-pipeline"
    postgres_dsn: str = "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha"
    min_pool_size: int = 2
    max_pool_size: int = 10
    brain_api: BrainApiConfig = Field(default_factory=BrainApiConfig)
    regular: RegularTrackConfig = Field(default_factory=RegularTrackConfig)
    power_pool: PowerPoolConfig = Field(default_factory=PowerPoolConfig)
    simulation_defaults: dict[str, Any] = Field(default_factory=dict)
    regions: dict[str, Any] = Field(default_factory=dict)
    funnel: dict[str, Any] = Field(default_factory=dict)
    theme_sync: ThemeSyncConfig = Field(default_factory=ThemeSyncConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    bandit: dict[str, Any] = Field(default_factory=dict)
    notifications: dict[str, Any] = Field(default_factory=dict)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_settings(config_path: str | Path | None = None) -> PipelineSettings:
    _load_dotenv_if_present(PROJECT_ROOT / ".env")
    path = Path(config_path) if config_path else PROJECT_ROOT / "config" / "settings.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    app_cfg = raw.get("app", {})
    db_cfg = raw.get("database", {})
    brain_cfg = dict(raw.get("brain_api", {}))

    if os.getenv("BRAIN_THEMES_ENDPOINT"):
        brain_cfg["themes_endpoint"] = os.environ["BRAIN_THEMES_ENDPOINT"]
    if os.getenv("AUTO_OPEN_BROWSER") is not None:
        brain_cfg["auto_open_browser"] = _parse_bool(
            os.getenv("AUTO_OPEN_BROWSER"), brain_cfg.get("auto_open_browser", True)
        )
    if os.getenv("AUTO_RESUME_ON_PERSONA") is not None:
        brain_cfg["auto_resume_on_persona"] = _parse_bool(
            os.getenv("AUTO_RESUME_ON_PERSONA"),
            brain_cfg.get("auto_resume_on_persona", True),
        )

    dsn_env = db_cfg.get("dsn_env", "POSTGRES_DSN")
    postgres_dsn = os.getenv(dsn_env) or db_cfg.get(
        "default_dsn", "postgresql://uditbajoriya@127.0.0.1:5432/brain_alpha"
    )

    tracks_cfg = raw.get("tracks", {})
    regions_path = path.parent / "regions.yaml"
    regions_cfg = (
        yaml.safe_load(regions_path.read_text(encoding="utf-8")) or {}
        if regions_path.exists()
        else {}
    )

    return PipelineSettings(
        project_root=PROJECT_ROOT,
        data_dir=PROJECT_ROOT / app_cfg.get("data_dir", "data"),
        pnl_dir=PROJECT_ROOT / app_cfg.get("pnl_dir", "data/pnl"),
        telemetry_dir=PROJECT_ROOT / app_cfg.get("telemetry_dir", "data/telemetry"),
        cookie_store_path=PROJECT_ROOT / app_cfg.get("cookie_store_path", "data/brain_cookies.enc"),
        keychain_service=app_cfg.get("keychain_service", "brain-alpha-pipeline"),
        postgres_dsn=postgres_dsn,
        min_pool_size=int(db_cfg.get("min_pool_size", 2)),
        max_pool_size=int(db_cfg.get("max_pool_size", 10)),
        brain_api=BrainApiConfig(**brain_cfg),
        regular=RegularTrackConfig(**tracks_cfg.get("regular", {})),
        power_pool=PowerPoolConfig(**tracks_cfg.get("power_pool", {})),
        simulation_defaults=raw.get("simulation_defaults", {}),
        regions=regions_cfg,
        funnel=raw.get("funnel", {}),
        theme_sync=ThemeSyncConfig(**raw.get("theme_sync", {})),
        llm=LlmConfig(**raw.get("llm", {})),
        bandit=raw.get("bandit", {}),
        notifications=raw.get("notifications", {}),
    )
