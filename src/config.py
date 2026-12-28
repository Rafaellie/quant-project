"""
Konfigurasi terpusat untuk quantitative trading framework.

Memuat konfigurasi dari:
  1. File YAML di config/*.yaml
  2. Environment variables (untuk rahasia seperti API keys, tokens)

Aturan:
  * RAHASIA (API key, token, password) HANYA dari environment variables.
  * Parameter trading (threshold, lot, risk limits) dari YAML.
  * Tidak ada hardcoded secret di source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Muat file .env jika ada (tidak akan overwrite env yang sudah ada)
load_dotenv(override=False)

BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = BASE_DIR / "config"


def _get_env(key: str, default: Any = None, required: bool = False) -> Any:
    """Ambil nilai dari environment variable."""
    val = os.getenv(key)
    if val is None:
        if required:
            raise RuntimeError(f"Environment variable wajib diatur: {key}")
        return default
    return val


def _get_env_float(key: str, default: float = 0.0, required: bool = False) -> float:
    val = _get_env(key, default, required)
    if val is None:
        return default
    return float(val)


def _get_env_int(key: str, default: int = 0, required: bool = False) -> int:
    val = _get_env(key, default, required)
    if val is None:
        return default
    return int(val)


def _get_env_bool(key: str, default: bool = False) -> bool:
    val = _get_env(key, str(default))
    if isinstance(val, bool):
        return val
    return str(val).lower() in ("1", "true", "yes", "on")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    """Merge rekursif dict override ke base."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


@dataclass
class AppConfig:
    """Root configuration untuk seluruh sistem."""

    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_files(cls, config_name: str = "default") -> "AppConfig":
        """Muati config dari config/<name>.yaml lalu override dengan env."""
        path = CONFIG_DIR / f"{config_name}.yaml"
        raw = load_yaml(path) if path.exists() else {}

        # Override dari environment variables (prefix: QTR_ atau nama spesifik)
        env_overrides: dict[str, Any] = {}

        # Kalshi
        kalshi_key = _get_env("KALSHI_API_KEY_ID")
        if kalshi_key:
            env_overrides.setdefault("kalshi", {})["api_key_id"] = kalshi_key
        kalshi_path = _get_env("KALSHI_PRIVATE_KEY_PATH")
        if kalshi_path:
            env_overrides.setdefault("kalshi", {})["private_key_path"] = kalshi_path

        # Telegram
        tg_token = _get_env("TELEGRAM_TOKEN")
        if tg_token:
            env_overrides.setdefault("notifications", {})["telegram_token"] = tg_token
        tg_chat = _get_env("TELEGRAM_CHAT_ID")
        if tg_chat:
            env_overrides.setdefault("notifications", {})["telegram_chat_id"] = tg_chat

        # Trading mode
        mode = _get_env("TRADING_MODE")
        if mode:
            env_overrides.setdefault("execution", {})["mode"] = mode
        env = _get_env("TRADING_ENV")
        if env:
            env_overrides.setdefault("execution", {})["env"] = env

        bankroll = _get_env_float("BANKROLL")
        if bankroll:
            env_overrides.setdefault("risk", {})["bankroll"] = bankroll

        raw = deep_merge(raw, env_overrides)
        return cls(raw=raw)

    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    @property
    def kalshi(self) -> dict[str, Any]:
        return self.raw.get("kalshi", {})

    @property
    def risk(self) -> dict[str, Any]:
        return self.raw.get("risk", {})

    @property
    def execution(self) -> dict[str, Any]:
        return self.raw.get("execution", {})

    @property
    def strategies(self) -> dict[str, Any]:
        return self.raw.get("strategies", {})

    @property
    def notifications(self) -> dict[str, Any]:
        return self.raw.get("notifications", {})

    @property
    def data(self) -> dict[str, Any]:
        return self.raw.get("data", {})


# Singleton instance (muat sekali di awal aplikasi)
config = AppConfig.from_files("default")