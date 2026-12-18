"""Response metadata, the model catalog, and the command catalog (Hermes-free).

Every field is read through tolerant accessors: a missing, ``None``,
wrong-typed, or raising field is omitted or reported as unknown, never raised.
Secret material is redacted, not reported.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any, Optional

from .payload import SECRET_MARKER, redact_secret_values
from .reasoning_modes import enrich_reasoning_modes

METADATA_SCHEMA = 1
METADATA_STRING_MAX = 256
MICROS_PER_USD = 1_000_000

COMMAND_ARGUMENT_MODES = frozenset({"options", "text", "mixed"})

# Narrower than the tool-payload heuristic: usage counters are named
# ``*_tokens`` and must stay readable in metadata.
_METADATA_SECRET_KEY_PARTS = (
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "private_key",
    "access_key",
    "client_secret",
    "session_key",
)

_USAGE_FIELDS = (
    ("input_tokens", ("input_tokens", "prompt_tokens")),
    ("output_tokens", ("output_tokens", "completion_tokens")),
    ("total_tokens", ("total_tokens",)),
    ("reasoning_tokens", ("reasoning_tokens",)),
    ("cache_read_tokens", ("cache_read_tokens", "cache_read_input_tokens")),
    (
        "cache_write_tokens",
        ("cache_write_tokens", "cache_creation_input_tokens"),
    ),
)


def read_field(source: Any, *names: str) -> Any:
    if source is None:
        return None
    for name in names:
        try:
            if isinstance(source, Mapping):
                value = source.get(name)
            else:
                value = getattr(source, name, None)
        except Exception:
            value = None
        if value is not None:
            return value
    return None


def read_metadata_field(source: Any, *names: str) -> Any:
    """A field read that never returns a value under a credential-shaped name."""
    for name in names:
        try:
            if isinstance(source, Mapping):
                value = source.get(name)
            else:
                value = getattr(source, name, None)
        except Exception:
            value = None
        if value is None:
            continue
        normalized = name.lower().replace("-", "_")
        if any(part in normalized for part in _METADATA_SECRET_KEY_PARTS):
            return SECRET_MARKER
        return value
    return None


def metadata_string(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > METADATA_STRING_MAX or "://" in text:
        return None
    return redact_secret_values(text)


def metadata_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def metadata_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def metadata_bool(value: Any) -> Optional[bool]:
    return value if isinstance(value, bool) else None


def usage_counters(
    source: Any, *, prefix: str = "", require_io: bool = False
) -> dict:
    counters: dict[str, int] = {}
    for name, aliases in _USAGE_FIELDS:
        value = metadata_int(
            read_metadata_field(source, *(f"{prefix}{alias}" for alias in aliases))
        )
        if value is not None:
            counters[name] = value
    if "total_tokens" not in counters:
        input_tokens = counters.get("input_tokens")
        output_tokens = counters.get("output_tokens")
        if input_tokens is not None and output_tokens is not None:
            counters["total_tokens"] = input_tokens + output_tokens
    if require_io and not {
        "input_tokens",
        "output_tokens",
        "total_tokens",
    } <= counters.keys():
        return {}
    return counters


def model_identity(settings: Any) -> dict:
    identity: dict[str, Any] = {}
    model = metadata_string(read_metadata_field(settings, "model", "model_name"))
    raw_provider = read_metadata_field(settings, "provider", "provider_name")
    provider = metadata_string(raw_provider)
    if provider is None:
        provider = metadata_string(
            read_metadata_field(raw_provider, "name", "value")
        )
    if model:
        identity["model"] = model
    if provider:
        identity["provider"] = provider
    return identity


def context_fields(source: Any) -> dict:
    compressor = read_metadata_field(source, "context_compressor")
    tokens = metadata_int(
        read_metadata_field(
            compressor,
            "last_prompt_tokens",
            "context_tokens",
            "current_tokens",
            "last_real_tokens",
        )
    )
    if tokens is None:
        tokens = metadata_int(
            read_metadata_field(source, "last_prompt_tokens", "context_tokens")
        )
    length = metadata_int(
        read_metadata_field(
            compressor, "context_length", "max_tokens", "context_window"
        )
    )
    if length is None:
        length = metadata_int(
            read_metadata_field(source, "context_length", "context_window")
        )
    if tokens is not None and length:
        tokens = min(tokens, length)
    fields: dict[str, Any] = {}
    if tokens is not None:
        fields["context_tokens"] = tokens
    if length is not None:
        fields["context_length"] = length
    if tokens is not None and length:
        fields["context_percent"] = max(
            0, min(100, round(tokens * 100 / length))
        )
    return fields


def session_usage(agent: Any) -> dict:
    usage = usage_counters(agent, prefix="session_")
    api_calls = metadata_int(
        read_metadata_field(agent, "session_api_calls", "api_calls")
    )
    if api_calls is not None:
        usage["api_calls"] = api_calls
    estimated = metadata_float(
        read_metadata_field(agent, "session_estimated_cost_usd", "estimated_cost_usd")
    )
    if estimated is not None:
        usage["estimated_cost_usd"] = estimated
    for field, names in (
        ("cost_status", ("session_cost_status", "cost_status")),
        ("cost_source", ("session_cost_source", "cost_source")),
    ):
        value = metadata_string(read_metadata_field(agent, *names))
        if value is not None:
            usage[field] = value
    usage.update(context_fields(agent))
    return usage


def _credits_state(agent: Any) -> Any:
    if agent is None:
        return None
    getter = getattr(agent, "get_credits_state", None)
    if callable(getter):
        try:
            state = getter()
        except Exception:
            state = None
        if inspect.isawaitable(state):
            close = getattr(state, "close", None)
            if callable(close):
                close()
            state = None
        if state is not None:
            return state
    try:
        return getattr(agent, "_credits_state", None)
    except Exception:
        return None


def _credits_available(credits: Any) -> bool:
    if credits is None:
        return False
    if isinstance(credits, Mapping):
        return True
    has_data = getattr(credits, "has_data", None)
    if has_data is True:
        return True
    from_header = getattr(credits, "from_header", None)
    if from_header is True:
        return True
    if has_data is not None or from_header is not None:
        return False
    return True


def _add_amount_pair(
    target: dict,
    source: Any,
    usd_name: str,
    micros_name: str,
    *,
    include_micros: bool = True,
) -> None:
    micros = metadata_int(read_metadata_field(source, micros_name))
    usd = metadata_float(read_metadata_field(source, usd_name))
    if usd is None and micros is not None:
        usd = round(micros / MICROS_PER_USD, 6)
    if micros is not None and include_micros:
        target[micros_name] = micros
    if usd is not None:
        target[usd_name] = usd


def _binding_flag(gauge: Any) -> bool:
    return (
        metadata_bool(
            read_metadata_field(gauge, "binding", "is_binding", "primary")
        )
        is True
    )


def _normalize_gauge(gauge: Any) -> Optional[dict]:
    result: dict[str, Any] = {}
    identifier = metadata_string(read_metadata_field(gauge, "id"))
    label = metadata_string(read_metadata_field(gauge, "label"))
    used_bp = metadata_int(read_metadata_field(gauge, "used_bp"))
    resets_at_ms = metadata_int(read_metadata_field(gauge, "resets_at_ms"))
    if identifier is not None:
        result["id"] = identifier
    if label is not None:
        result["label"] = label
    if used_bp is not None:
        result["used_bp"] = used_bp
    if resets_at_ms is not None:
        result["resets_at_ms"] = resets_at_ms
    return result or None


def _plan_gauge(credits: Any) -> Optional[dict]:
    direct = read_metadata_field(credits, "plan_gauge")
    if direct is not None:
        return _normalize_gauge(direct)
    gauges = read_metadata_field(credits, "gauges")
    if not isinstance(gauges, (list, tuple)):
        gauges = read_metadata_field(credits, "plan_gauges")
    if not isinstance(gauges, (list, tuple)) or not gauges:
        return None
    binding = read_metadata_field(credits, "binding_gauge")
    if binding is None:
        binding = next(
            (gauge for gauge in gauges if _binding_flag(gauge)), None
        )
    full = read_metadata_field(binding, "full") if binding is not None else None
    if full is None and binding is not None:
        used_bp = metadata_int(read_metadata_field(binding, "used_bp"))
        full = used_bp is not None and used_bp >= 10000
    day = next(
        (
            gauge
            for gauge in gauges
            if read_metadata_field(gauge, "id") == "day"
            and read_metadata_field(gauge, "scope") == "all"
        ),
        None,
    )
    chosen = binding if binding is not None and full else (day or binding)
    if chosen is None:
        chosen = gauges[0]
    return _normalize_gauge(chosen)


def account_balance(credits: Any, fallback_provider: Optional[str]) -> dict:
    if not _credits_available(credits):
        return {}
    fields: dict[str, Any] = {}
    _add_amount_pair(fields, credits, "remaining_usd", "remaining_micros")
    _add_amount_pair(
        fields, credits, "subscription_usd", "subscription_micros"
    )
    _add_amount_pair(
        fields,
        credits,
        "subscription_limit_usd",
        "subscription_limit_micros",
        include_micros=False,
    )
    _add_amount_pair(fields, credits, "purchased_usd", "purchased_micros")
    paid_access = metadata_bool(read_metadata_field(credits, "paid_access"))
    if paid_access is not None:
        fields["paid_access"] = paid_access
    as_of_ms = metadata_int(read_metadata_field(credits, "as_of_ms"))
    if as_of_ms:
        fields["as_of_ms"] = as_of_ms
    gauge = _plan_gauge(credits)
    if gauge is not None:
        fields["plan_gauge"] = gauge
    if not fields:
        return {}
    balance: dict[str, Any] = {}
    provider = metadata_string(read_metadata_field(credits, "provider"))
    provider = provider or fallback_provider
    if provider:
        balance["provider"] = provider
    balance.update(fields)
    return balance


def _captured_session_usage(stats: Any) -> dict:
    if not isinstance(stats, Mapping):
        return {}
    usage = usage_counters(stats)
    api_calls = metadata_int(read_metadata_field(stats, "api_calls"))
    if api_calls is not None:
        usage["api_calls"] = api_calls
    usage.update(context_fields(stats))
    return usage


def build_metadata(
    *,
    generated_at: str,
    latency_ms: int,
    model_settings: Any = None,
    turn_usage: Any = None,
    session_stats: Any = None,
    agent: Any = None,
) -> dict:
    metadata: dict[str, Any] = {
        "schema": METADATA_SCHEMA,
        "generated_at": generated_at,
        "latency_ms": max(0, metadata_int(latency_ms) or 0),
    }
    identity = model_identity(model_settings)
    metadata.update(identity)
    usage = usage_counters(turn_usage, require_io=True)
    if usage:
        metadata["usage"] = usage
    session = session_usage(agent)
    session.update(_captured_session_usage(session_stats))
    if session:
        metadata["session_usage"] = session
    balance = account_balance(_credits_state(agent), identity.get("provider"))
    if balance:
        metadata["balance"] = balance
    return metadata


def utc_timestamp(epoch_seconds: Optional[float] = None) -> str:
    moment = (
        datetime.fromtimestamp(epoch_seconds, tz=timezone.utc)
        if epoch_seconds is not None
        else datetime.now(timezone.utc)
    )
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def session_latency_ms(session: Any) -> int:
    started = getattr(session, "started_monotonic", None)
    if started is None:
        return 0
    return max(0, int(round((time.monotonic() - started) * 1000)))


def model_picker_row(entry: Any, current_provider: str) -> dict:
    models = read_metadata_field(entry, "models")
    total_models = read_metadata_field(entry, "total_models")
    if total_models is None and isinstance(models, (list, tuple)):
        total_models = len(models)
    slug = read_metadata_field(entry, "slug")
    is_current = read_metadata_field(entry, "is_current")
    if not isinstance(is_current, bool):
        is_current = isinstance(slug, str) and slug == current_provider
    row = {
        "slug": slug,
        "name": read_metadata_field(entry, "name"),
        "models": models,
        "total_models": total_models,
        "is_current": is_current,
    }
    modes = read_metadata_field(entry, "modes")
    if isinstance(modes, Mapping):
        row["modes"] = modes
    return row


def build_model_catalog_provider(
    adapter: Any,
    *,
    source_for: Callable[[str, str], Any],
    make_chat_id: Callable[[str, str], str],
    max_models: int,
    include_moa: bool = True,
    on_error: Optional[Callable[[Exception], None]] = None,
) -> Optional[Callable[..., Any]]:
    """Read a session's model catalog through Hermes' public accessors."""
    settings_accessor = getattr(adapter, "get_session_model_settings", None)
    providers_accessor = getattr(
        adapter, "list_session_model_picker_providers", None
    )
    if not callable(settings_accessor) or not callable(providers_accessor):
        return None

    async def read_catalog(client_key: str, session_id: str) -> Any:
        def read() -> Optional[dict]:
            source = source_for(client_key, make_chat_id(client_key, session_id))
            settings = settings_accessor(source)
            providers = providers_accessor(
                source,
                max_models=max_models,
                include_moa=include_moa,
            )
            if settings is None or providers is None:
                return None
            if not isinstance(providers, (list, tuple)):
                return None
            identity = model_identity(settings)
            current_provider = identity.get("provider", "")
            catalog = {
                "providers": [
                    model_picker_row(entry, current_provider)
                    for entry in providers
                ],
                "current_model": identity.get("model", ""),
                "current_provider": current_provider,
            }
            current_mode = metadata_string(
                read_metadata_field(settings, "mode")
            )
            if current_mode:
                catalog["current_mode"] = current_mode
            return enrich_reasoning_modes(
                adapter, source, settings, catalog
            )

        try:
            return await asyncio.to_thread(read)
        except Exception as exc:
            if on_error is not None:
                on_error(exc)
            return None

    return read_catalog


# -- command catalog --------------------------------------------------------


def normalize_command_name(name: str) -> str:
    return name.strip().lstrip("/").lower().replace("_", "-")


def fallback_command_catalog(plugin_commands: Mapping[str, Mapping]) -> list[dict]:
    """The plugin's own commands, used when Hermes exposes no registry."""
    catalog: list[dict] = []
    for name, meta in plugin_commands.items():
        hint = meta.get("args_hint")
        hint = hint.strip() if isinstance(hint, str) else ""
        description = meta.get("description")
        catalog.append(
            {
                "name": name,
                "description": (
                    description if isinstance(description, str) else "Plugin command"
                ),
                "category": "Plugins",
                "args_hint": hint,
                "argument_mode": (
                    meta.get("argument_mode")
                    if meta.get("argument_mode") in COMMAND_ARGUMENT_MODES
                    else ("text" if hint else None)
                ),
                "aliases": [name.replace("_", "-")],
                "subcommands": [],
            }
        )
    return catalog


def build_command_catalog(
    plugin_commands: Mapping[str, Mapping],
    *,
    client_key: str = "",
    session_id: str = "",
) -> list[dict]:
    """Gateway-available built-ins plus plugin slash commands, built lazily.

    Any Hermes import or registry failure degrades to the plugin's own commands
    so the hello still succeeds.
    """
    del client_key, session_id  # accepted for the transport provider signature
    try:
        from hermes_cli import commands as hermes_commands
    except Exception:
        return fallback_command_catalog(plugin_commands)

    normalize = getattr(
        hermes_commands, "normalize_command_name", normalize_command_name
    )
    infer_mode = getattr(hermes_commands, "infer_argument_mode", None)
    is_available = getattr(hermes_commands, "_is_gateway_available", None)
    overrides = None
    if callable(is_available):
        resolve_gates = getattr(hermes_commands, "_resolve_config_gates", None)
        if callable(resolve_gates):
            try:
                overrides = resolve_gates()
            except Exception:
                overrides = None

    try:
        registry = list(getattr(hermes_commands, "COMMAND_REGISTRY", ()))
    except Exception:
        return fallback_command_catalog(plugin_commands)

    catalog: list[dict] = []
    builtin_keys: set[str] = set()
    for command in registry:
        name = getattr(command, "name", None)
        if not isinstance(name, str) or not name:
            continue
        aliases = [
            alias
            for alias in getattr(command, "aliases", ()) or ()
            if isinstance(alias, str) and alias
        ]
        builtin_keys.add(normalize(name))
        builtin_keys.update(normalize(alias) for alias in aliases)
        if callable(is_available):
            try:
                available = is_available(command, overrides)
            except TypeError:
                try:
                    available = is_available(command)
                except Exception:
                    available = not getattr(command, "cli_only", False)
            except Exception:
                available = not getattr(command, "cli_only", False)
        else:
            available = not getattr(command, "cli_only", False)
        if not available:
            continue
        describe = getattr(command, "describe", None)
        try:
            description = (
                describe()
                if callable(describe)
                else getattr(command, "description", "")
            )
        except Exception:
            description = getattr(command, "description", "")
        argument_mode = None
        if callable(infer_mode):
            try:
                argument_mode = infer_mode(command)
            except Exception:
                argument_mode = getattr(command, "argument_mode", None)
        else:
            argument_mode = getattr(command, "argument_mode", None)
        catalog.append(
            {
                "name": name,
                "description": description,
                "category": getattr(command, "category", ""),
                "args_hint": getattr(command, "args_hint", ""),
                "argument_mode": argument_mode,
                "aliases": aliases,
                "subcommands": [
                    subcommand
                    for subcommand in getattr(command, "subcommands", ()) or ()
                    if isinstance(subcommand, str) and subcommand
                ],
            }
        )

    try:
        from hermes_cli import plugins as hermes_plugins

        plugin_entries = hermes_plugins.get_plugin_commands() or {}
        if not isinstance(plugin_entries, dict):
            raise TypeError("plugin commands must be a dict")
    except Exception:
        plugin_entries = dict(plugin_commands)

    merged: dict[str, dict] = {}
    for name, meta in plugin_entries.items():
        if not isinstance(name, str) or not isinstance(meta, Mapping):
            continue
        key = normalize(name)
        if key in builtin_keys:
            continue
        existing = merged.get(key)
        if existing is not None:
            if name != existing["name"] and name not in existing["aliases"]:
                existing["aliases"].append(name)
            continue
        hint = meta.get("args_hint")
        hint = hint.strip() if isinstance(hint, str) else ""
        argument_mode = meta.get("argument_mode")
        if argument_mode not in COMMAND_ARGUMENT_MODES:
            argument_mode = "text" if hint else None
        description = meta.get("description")
        entry = {
            "name": name,
            "description": (
                description if isinstance(description, str) else "Plugin command"
            ),
            "category": "Plugins",
            "args_hint": hint,
            "argument_mode": argument_mode,
            "aliases": [],
            "subcommands": [],
        }
        merged[key] = entry
        catalog.append(entry)
    return catalog
