"""Guarded derivation of reasoning modes for the model catalog.

Hermes imports and lookups are lazy and every failure is suppressed, so the
package still imports and tests in a plain Python environment.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)


def _field(source: Any, *names: str) -> Any:
    if source is None:
        return None
    for name in names:
        try:
            value = (
                source.get(name)
                if isinstance(source, Mapping)
                else getattr(source, name, None)
            )
        except Exception:
            value = None
        if value is not None:
            return value
    return None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _base_url(value: Any) -> str:
    """Keep only scheme, host, and path so credentials never leave the helper."""
    text = _text(value)
    if not text:
        return ""
    try:
        parts = urlsplit(text)
        if not parts.scheme or not parts.hostname:
            return ""
        _ = parts.port
    except ValueError:
        return ""
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _normalized_levels(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    levels: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        level = value.strip().lower()
        if not level or level in seen:
            continue
        seen.add(level)
        levels.append(level)
    return levels


def _log_failure(exc: Exception) -> None:
    logger.debug("reasoning mode derivation failed: %s", type(exc).__name__)


def _offered_levels(provider: str, model: str, base_url: str) -> list[str]:
    try:
        from agent.reasoning_effort import offered_effort_levels
    except Exception as exc:
        _log_failure(exc)
        return []
    try:
        return _normalized_levels(offered_effort_levels(provider, model, base_url))
    except Exception as exc:
        _log_failure(exc)
        return []


def _current_mode(config: Any) -> Optional[str]:
    if config is None:
        return "medium"
    if isinstance(config, Mapping):
        enabled = config.get("enabled")
        effort = config.get("effort")
    else:
        if isinstance(
            config,
            (str, bytes, bytearray, int, float, bool, list, tuple, set, frozenset),
        ):
            return None
        enabled = getattr(config, "enabled", None)
        effort = getattr(config, "effort", None)
    if enabled is False:
        return "none"
    return _text(effort).lower() or "medium"


def _resolved_current_mode(
    adapter: Any, source: Any, model: str
) -> Optional[str]:
    try:
        runner = _field(adapter, "gateway_runner")
        if runner is None:
            return None
        resolve = getattr(runner, "_resolve_session_reasoning_config", None)
        if not callable(resolve):
            return None
        return _current_mode(resolve(source=source, model=model))
    except Exception as exc:
        _log_failure(exc)
        return None


def _active_row(
    rows: Any, model: str, provider: str
) -> Optional[dict[str, Any]]:
    if not isinstance(rows, (list, tuple)):
        return None
    for row in rows:
        if not isinstance(row, dict):
            continue
        if provider:
            if row.get("slug") == provider:
                return row
        else:
            models = row.get("models")
            if isinstance(models, (list, tuple)) and model in models:
                return row
    return None


def enrich_reasoning_modes(
    adapter: Any, source: Any, settings: Any, catalog: dict[str, Any]
) -> dict[str, Any]:
    """Attach derived active-model modes and current mode when accessors omit them."""
    active_model = _text(
        _field(settings, "model", "model_name")
    ) or _text(catalog.get("current_model"))
    active_provider = _text(
        _field(settings, "provider", "provider_name")
    ) or _text(catalog.get("current_provider"))
    if not active_model:
        return catalog
    row = _active_row(catalog.get("providers"), active_model, active_provider)
    if row is None:
        return catalog
    base_url = _base_url(_field(settings, "base_url"))

    existing_modes = row.get("modes")
    if not isinstance(existing_modes, Mapping):
        existing_modes = None
    existing_entry = (
        existing_modes.get(active_model)
        if existing_modes is not None
        else None
    )
    if existing_entry:
        offered = _normalized_levels(existing_entry)
    else:
        offered = _offered_levels(active_provider, active_model, base_url)
        if len(offered) > 1:
            modes = dict(existing_modes) if existing_modes is not None else {}
            modes[active_model] = offered
            row["modes"] = modes
        else:
            offered = []

    if "current_mode" not in catalog and offered:
        current = _resolved_current_mode(adapter, source, active_model)
        if current is not None and current in offered:
            catalog["current_mode"] = current
    return catalog
