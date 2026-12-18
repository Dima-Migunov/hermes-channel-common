"""Gateway metadata: tolerant reads, usage figures, catalogs, no secrets."""

from __future__ import annotations

import logging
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


def _install_fake_reasoning(monkeypatch, offered=None) -> None:
    module = types.ModuleType("agent.reasoning_effort")
    if offered is not None:
        module.offered_effort_levels = offered
    package = types.ModuleType("agent")
    package.reasoning_effort = module
    monkeypatch.setitem(sys.modules, "agent", package)
    monkeypatch.setitem(sys.modules, "agent.reasoning_effort", module)


def _block_reasoning(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "agent", None)
    monkeypatch.setitem(sys.modules, "agent.reasoning_effort", None)


def _catalog_provider(settings, providers, *, runner=None):
    adapter = SimpleNamespace(
        get_session_model_settings=lambda source: settings,
        list_session_model_picker_providers=lambda source, max_models, include_moa: providers,
    )
    if runner is not None:
        adapter.gateway_runner = runner
    return build_model_catalog_provider(
        adapter,
        source_for=lambda client, chat: {"client": client, "chat": chat},
        make_chat_id=lambda client, session: f"{client}:{session}",
        max_models=10,
    )


@pytest.mark.asyncio
async def test_model_catalog_derives_active_reasoning_modes(monkeypatch) -> None:
    calls = []

    def offered_levels(provider, model, base_url):
        calls.append((provider, model, base_url))
        return (" High ", "low", "high", 7, "medium")

    _install_fake_reasoning(monkeypatch, offered_levels)
    entries = [
        {
            "slug": "openai",
            "name": "OpenAI",
            "models": ["gpt-4", "gpt-5"],
            "modes": {"gpt-4": ["legacy"]},
        },
        {"slug": "anthropic", "name": "Anthropic", "models": ["claude"]},
    ]
    provider = _catalog_provider(
        {
            "model": "gpt-5",
            "provider": "openai",
            "base_url": "https://user:secret@api.example.test/v1?key=secret#frag",
        },
        entries,
    )
    catalog = await provider("node", "session")

    assert calls == [("openai", "gpt-5", "https://api.example.test/v1")]
    assert catalog["providers"][0]["modes"] == {
        "gpt-4": ["legacy"],
        "gpt-5": ["high", "low", "medium"],
    }
    assert "modes" not in catalog["providers"][1]
    assert entries[0]["modes"] == {"gpt-4": ["legacy"]}
    assert "current_mode" not in catalog


@pytest.mark.asyncio
async def test_model_catalog_derives_modes_into_first_listing_provider(
    monkeypatch,
) -> None:
    calls = []

    def offered_levels(provider, model, base_url):
        calls.append((provider, model, base_url))
        return ("low", "high")

    _install_fake_reasoning(monkeypatch, offered_levels)
    provider = _catalog_provider(
        {"model": "claude", "provider": ""},
        [
            {"slug": "openai", "name": "OpenAI", "models": ["gpt-5"]},
            {
                "slug": "anthropic",
                "name": "Anthropic",
                "models": ["claude", "claude-2"],
            },
            {"slug": "other", "name": "Other", "models": ["claude"]},
        ],
    )
    catalog = await provider("node", "session")

    assert calls == [("", "claude", "")]
    assert "modes" not in catalog["providers"][0]
    assert catalog["providers"][1]["modes"] == {"claude": ["low", "high"]}
    assert "modes" not in catalog["providers"][2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("levels", "result", "expected"),
    [
        (("none", "low", "medium", "high"), {"enabled": True, "effort": "high"}, "high"),
        (("none", "low", "medium", "high"), {"enabled": False}, "none"),
        (("none", "low", "medium", "high"), None, "medium"),
        (("none", "low", "medium", "high"), {}, "medium"),
        (("low", "medium"), {"enabled": True, "effort": "high"}, None),
        (("low", "medium"), {"enabled": False}, None),
        (("low", "high"), None, None),
    ],
)
async def test_model_catalog_derives_current_mode_from_runner(
    monkeypatch, levels, result, expected
) -> None:
    _install_fake_reasoning(monkeypatch, lambda provider, model, base_url: levels)
    seen = []

    def resolve(*, source, model):
        seen.append((source, model))
        return result

    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai"},
        [{"slug": "openai", "name": "OpenAI", "models": ["gpt-5"]}],
        runner=SimpleNamespace(_resolve_session_reasoning_config=resolve),
    )
    catalog = await provider("node", "session")

    assert seen == [({"client": "node", "chat": "node:session"}, "gpt-5")]
    assert catalog["providers"][0]["modes"] == {"gpt-5": list(levels)}
    if expected is None:
        assert "current_mode" not in catalog
    else:
        assert catalog["current_mode"] == expected


@pytest.mark.asyncio
async def test_model_catalog_preserves_accessor_mode_data(monkeypatch) -> None:
    offered_calls = []

    def offered_levels(*args):
        offered_calls.append(args)
        return ("low", "high")

    _install_fake_reasoning(monkeypatch, offered_levels)
    runner_calls = []

    def resolve(**kwargs):
        runner_calls.append(kwargs)
        return {"enabled": True, "effort": "high"}

    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai", "mode": "thinking"},
        [
            {
                "slug": "openai",
                "name": "OpenAI",
                "models": ["gpt-5"],
                "modes": {"gpt-5": ["instant", "thinking"]},
            }
        ],
        runner=SimpleNamespace(_resolve_session_reasoning_config=resolve),
    )
    catalog = await provider("node", "session")

    assert catalog["current_mode"] == "thinking"
    assert catalog["providers"][0]["modes"] == {"gpt-5": ["instant", "thinking"]}
    assert offered_calls == []
    assert runner_calls == []


@pytest.mark.asyncio
async def test_model_catalog_derives_current_mode_when_modes_come_from_accessor(
    monkeypatch,
) -> None:
    _install_fake_reasoning(monkeypatch, lambda *args: ("low", "high"))
    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai"},
        [
            {
                "slug": "openai",
                "name": "OpenAI",
                "models": ["gpt-5"],
                "modes": {"gpt-5": ["instant", "thinking"]},
            }
        ],
        runner=SimpleNamespace(
            _resolve_session_reasoning_config=lambda *, source, model: {
                "enabled": True,
                "effort": "thinking",
            }
        ),
    )
    catalog = await provider("node", "session")

    assert catalog["providers"][0]["modes"] == {"gpt-5": ["instant", "thinking"]}
    assert catalog["current_mode"] == "thinking"


@pytest.mark.asyncio
async def test_model_catalog_ignores_unavailable_reasoning_helpers(monkeypatch) -> None:
    _block_reasoning(monkeypatch)
    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai"},
        [{"slug": "openai", "name": "OpenAI", "models": ["gpt-5"]}],
        runner=SimpleNamespace(
            _resolve_session_reasoning_config=lambda *, source, model: {
                "enabled": True,
                "effort": "high",
            }
        ),
    )
    catalog = await provider("node", "session")

    assert "modes" not in catalog["providers"][0]
    assert "current_mode" not in catalog


@pytest.mark.asyncio
async def test_model_catalog_ignores_reasoning_module_without_offered_levels(
    monkeypatch,
) -> None:
    _install_fake_reasoning(monkeypatch)
    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai"},
        [{"slug": "openai", "name": "OpenAI", "models": ["gpt-5"]}],
    )
    catalog = await provider("node", "session")

    assert "modes" not in catalog["providers"][0]
    assert "current_mode" not in catalog


@pytest.mark.asyncio
async def test_model_catalog_ignores_failing_reasoning_helpers(
    monkeypatch, caplog
) -> None:
    def boom(*args):
        raise RuntimeError("secret-token")

    _install_fake_reasoning(monkeypatch, boom)
    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai"},
        [{"slug": "openai", "name": "OpenAI", "models": ["gpt-5"]}],
        runner=SimpleNamespace(
            _resolve_session_reasoning_config=lambda *, source, model: {
                "enabled": True,
                "effort": "high",
            }
        ),
    )
    with caplog.at_level(logging.DEBUG):
        catalog = await provider("node", "session")

    assert "modes" not in catalog["providers"][0]
    assert "current_mode" not in catalog
    assert "RuntimeError" in caplog.text
    assert "secret-token" not in caplog.text


@pytest.mark.asyncio
async def test_model_catalog_keeps_derived_modes_when_runner_fails(
    monkeypatch, caplog
) -> None:
    _install_fake_reasoning(monkeypatch, lambda *args: ("low", "high"))

    def boom(*, source, model):
        raise RuntimeError("secret-token")

    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai"},
        [{"slug": "openai", "name": "OpenAI", "models": ["gpt-5"]}],
        runner=SimpleNamespace(_resolve_session_reasoning_config=boom),
    )
    with caplog.at_level(logging.DEBUG):
        catalog = await provider("node", "session")

    assert catalog["providers"][0]["modes"] == {"gpt-5": ["low", "high"]}
    assert "current_mode" not in catalog
    assert "RuntimeError" in caplog.text
    assert "secret-token" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("levels", [(), ("low",), [7], "low", None])
async def test_model_catalog_ignores_zero_or_one_offered_levels(
    monkeypatch, levels
) -> None:
    _install_fake_reasoning(monkeypatch, lambda *args: levels)
    provider = _catalog_provider(
        {"model": "gpt-5", "provider": "openai"},
        [{"slug": "openai", "name": "OpenAI", "models": ["gpt-5"]}],
        runner=SimpleNamespace(
            _resolve_session_reasoning_config=lambda *, source, model: {
                "enabled": False,
            }
        ),
    )
    catalog = await provider("node", "session")

    assert "modes" not in catalog["providers"][0]
    assert "current_mode" not in catalog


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
