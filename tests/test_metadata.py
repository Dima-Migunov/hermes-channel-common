"""Gateway metadata: tolerant reads, usage figures, catalogs, no secrets."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from hermes_channel_common.metadata import (
    build_command_catalog,
    build_metadata,
    build_model_catalog_provider,
    fallback_command_catalog,
    metadata_int,
    metadata_string,
    normalize_command_name,
    read_metadata_field,
)


def test_missing_field_is_omitted_and_others_survive() -> None:
    metadata = build_metadata(
        generated_at="2026-01-01T00:00:00.000Z",
        latency_ms=12,
        model_settings={"provider": "openai"},
    )
    assert metadata["latency_ms"] == 12
    assert metadata["provider"] == "openai"
    assert "model" not in metadata


def test_wrong_typed_field_is_unknown_not_coerced() -> None:
    metadata = build_metadata(
        generated_at="2026-01-01T00:00:00.000Z",
        latency_ms="fast",  # type: ignore[arg-type]
        model_settings=SimpleNamespace(model=123, provider=None),
    )
    assert metadata["latency_ms"] == 0
    assert "model" not in metadata


def test_usage_counters_are_reported() -> None:
    metadata = build_metadata(
        generated_at="2026-01-01T00:00:00.000Z",
        latency_ms=1,
        turn_usage={"input_tokens": 10, "output_tokens": 4},
        agent=SimpleNamespace(
            session_input_tokens=100,
            session_output_tokens=20,
            session_api_calls=3,
            context_length=1000,
            last_prompt_tokens=250,
        ),
    )
    assert metadata["usage"] == {
        "input_tokens": 10,
        "output_tokens": 4,
        "total_tokens": 14,
    }
    assert metadata["session_usage"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "api_calls": 3,
        "context_tokens": 250,
        "context_length": 1000,
        "context_percent": 25,
    }


def test_usage_unavailable_still_carries_other_fields() -> None:
    metadata = build_metadata(
        generated_at="2026-01-01T00:00:00.000Z",
        latency_ms=0,
        model_settings={"model": "m"},
    )
    assert "usage" not in metadata
    assert "session_usage" not in metadata
    assert metadata["model"] == "m"


def test_credential_named_field_is_redacted() -> None:
    assert read_metadata_field({"api_key": "secret-value"}, "api_key") == "[redacted]"
    assert metadata_string("token=abcdefghijk") == "[redacted]"


def test_usage_accessor_does_not_expose_a_credential() -> None:
    assert metadata_int(None) is None


@pytest.mark.asyncio
async def test_model_catalog_readable() -> None:
    adapter = SimpleNamespace(
        get_session_model_settings=lambda source: {
            "model": "gpt-5",
            "provider": "openai",
        },
        list_session_model_picker_providers=lambda source, max_models, include_moa: [
            {"slug": "openai", "name": "OpenAI", "models": ["gpt-5", "gpt-4"]}
        ],
    )
    provider = build_model_catalog_provider(
        adapter,
        source_for=lambda client, chat: {"client": client, "chat": chat},
        make_chat_id=lambda client, session: f"{client}:{session}",
        max_models=10,
    )
    assert provider is not None
    catalog = await provider("node", "session")
    assert catalog["current_model"] == "gpt-5"
    assert catalog["current_provider"] == "openai"
    assert "current_mode" not in catalog
    assert catalog["providers"] == [
        {
            "slug": "openai",
            "name": "OpenAI",
            "models": ["gpt-5", "gpt-4"],
            "total_models": 2,
            "is_current": True,
        }
    ]


@pytest.mark.asyncio
async def test_model_catalog_carries_mode_data() -> None:
    adapter = SimpleNamespace(
        get_session_model_settings=lambda source: {
            "model": "gpt-5",
            "provider": "openai",
            "mode": "thinking",
        },
        list_session_model_picker_providers=lambda source, max_models, include_moa: [
            {
                "slug": "openai",
                "name": "OpenAI",
                "models": ["gpt-5", "gpt-4"],
                "modes": {"gpt-5": ["instant", "thinking"]},
            }
        ],
    )
    provider = build_model_catalog_provider(
        adapter,
        source_for=lambda client, chat: {"client": client, "chat": chat},
        make_chat_id=lambda client, session: f"{client}:{session}",
        max_models=10,
    )
    catalog = await provider("node", "session")
    assert catalog["current_mode"] == "thinking"
    assert catalog["providers"][0]["modes"] == {"gpt-5": ["instant", "thinking"]}


@pytest.mark.asyncio
async def test_model_catalog_tolerates_bad_mode_data() -> None:
    adapter = SimpleNamespace(
        get_session_model_settings=lambda source: {
            "model": "gpt-5",
            "provider": "openai",
            "mode": 7,
        },
        list_session_model_picker_providers=lambda source, max_models, include_moa: [
            {
                "slug": "openai",
                "name": "OpenAI",
                "models": ["gpt-5"],
                "modes": "nope",
            }
        ],
    )
    provider = build_model_catalog_provider(
        adapter,
        source_for=lambda client, chat: {"client": client, "chat": chat},
        make_chat_id=lambda client, session: f"{client}:{session}",
        max_models=10,
    )
    catalog = await provider("node", "session")
    assert "current_mode" not in catalog
    assert "modes" not in catalog["providers"][0]


@pytest.mark.asyncio
async def test_model_catalog_unreadable() -> None:
    assert (
        build_model_catalog_provider(
            SimpleNamespace(),
            source_for=lambda client, chat: None,
            make_chat_id=lambda client, session: session,
            max_models=10,
        )
        is None
    )

    def boom(*args, **kwargs):
        raise RuntimeError("no")

    adapter = SimpleNamespace(
        get_session_model_settings=boom,
        list_session_model_picker_providers=boom,
    )
    provider = build_model_catalog_provider(
        adapter,
        source_for=lambda client, chat: None,
        make_chat_id=lambda client, session: session,
        max_models=10,
    )
    assert provider is not None
    assert await provider("node", "session") is None


def test_command_name_normalization() -> None:
    assert normalize_command_name(" /Iroh_Info ") == "iroh-info"


def test_fallback_catalog_gives_plugin_commands_their_alias() -> None:
    catalog = fallback_command_catalog(
        {"iroh_info": {"description": "Info", "args_hint": ""}}
    )
    assert catalog == [
        {
            "name": "iroh_info",
            "description": "Info",
            "category": "Plugins",
            "args_hint": "",
            "argument_mode": None,
            "aliases": ["iroh-info"],
            "subcommands": [],
        }
    ]


def _install_fake_hermes(monkeypatch, registry, plugin_commands) -> None:
    commands = types.ModuleType("hermes_cli.commands")
    commands.COMMAND_REGISTRY = registry
    plugins = types.ModuleType("hermes_cli.plugins")
    plugins.get_plugin_commands = lambda: plugin_commands
    package = types.ModuleType("hermes_cli")
    package.commands = commands
    package.plugins = plugins
    monkeypatch.setitem(sys.modules, "hermes_cli", package)
    monkeypatch.setitem(sys.modules, "hermes_cli.commands", commands)
    monkeypatch.setitem(sys.modules, "hermes_cli.plugins", plugins)


def test_command_catalog_merges_hermes_and_plugin_commands(monkeypatch) -> None:
    _install_fake_hermes(
        monkeypatch,
        [SimpleNamespace(name="help", aliases=[], description="Help", category="Core")],
        {
            "iroh_info": {"description": "Node info", "args_hint": ""},
            "iroh-info": {"description": "Node info", "args_hint": ""},
        },
    )
    catalog = build_command_catalog({"iroh_info": {"description": "Node info"}})
    names = [entry["name"] for entry in catalog]
    assert names == ["help", "iroh_info"]
    plugin_entry = catalog[1]
    assert plugin_entry["category"] == "Plugins"
    assert plugin_entry["aliases"] == ["iroh-info"]


def test_command_catalog_falls_back_when_registry_is_unavailable(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "hermes_cli", None)
    catalog = build_command_catalog(
        {"iroh_info": {"description": "Info", "args_hint": "<node>"}}
    )
    assert catalog[0]["name"] == "iroh_info"
    assert catalog[0]["aliases"] == ["iroh-info"]
    assert catalog[0]["argument_mode"] == "text"
