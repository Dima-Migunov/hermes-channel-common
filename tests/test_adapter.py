"""Adapter core: contract, delivery, session sources, and registration gates."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

from hermes_channel_common.adapter import (
    ChannelCore,
    RegistrationError,
    ResponseRouter,
    build_adapter_class,
    live_agent,
    validate_registration,
)
from hermes_channel_common.adapter import _execution_payload


class SendResult:
    def __init__(self, **fields) -> None:
        self.fields = fields
        for key, value in fields.items():
            setattr(self, key, value)


class FakeSession:
    def __init__(self, chat_id: str = "chat") -> None:
        self.chat_id = chat_id
        self.terminal = False
        self.cancelled = False
        self.slash_prompt = False
        self.appended: list[str] = []
        self.frames: list[tuple] = []
        self.finished: dict | None = None
        self.started_monotonic = 0.0

    async def append(self, text: str) -> None:
        self.appended.append(text)

    async def emit_tool(self, *args, **kwargs) -> bool:
        self.frames.append((args, kwargs))
        return True

    async def emit_tool_wait(self, *args, **kwargs) -> bool:
        self.frames.append((args, kwargs))
        return True

    async def emit_tool_result(self, *args, **kwargs) -> None:
        self.frames.append((args, kwargs))

    async def finish(self, metadata=None) -> None:
        self.finished = metadata


class FakeServer:
    def __init__(self, sessions: dict[str, FakeSession] | None = None) -> None:
        self.sessions = sessions or {}

    def session_for(self, chat_id: str):
        return self.sessions.get(chat_id)


class FakeBase:
    def __init__(self, config, platform) -> None:
        self.config = config
        self.platform = platform


def _core(prefix: str = "iroh_", name: str = "iroh") -> ChannelCore:
    return ChannelCore(
        platform_name=name,
        label=name.title(),
        hint="hint",
        tool_prefix=prefix,
        stream_source=lambda adapter, session: {"source": session.chat_id},
        clarify_skip=f"__{name}_skip__",
        clarify_cancel=f"__{name}_cancel__",
    )


def _adapter(core: ChannelCore, sessions: dict[str, FakeSession] | None = None):
    adapter_class = build_adapter_class(core, FakeBase, f"{core.platform_name}-platform", SendResult)
    adapter = adapter_class({})
    adapter._server = FakeServer(sessions or {})
    return adapter


@pytest.mark.asyncio
async def test_delivery_without_an_active_stream_returns_and_queues_nothing() -> None:
    core = _core()
    adapter = _adapter(core)
    result = await adapter.send("chat", "hello")
    assert result.success is False
    assert result.error == "no active iroh stream"
    assert core.router._last == {}


@pytest.mark.asyncio
async def test_delivery_with_an_active_stream_writes_and_finishes() -> None:
    core = _core()
    session = FakeSession()
    adapter = _adapter(core, {"chat": session})
    result = await adapter.send("chat", "hello", metadata={"final": True})
    assert result.success is True
    assert session.appended == ["hello"]
    assert session.finished is not None
    assert session.finished["schema"] == 1


def test_response_router_converts_cumulative_content_to_deltas() -> None:
    router = ResponseRouter()
    assert router.consume("chat", "Hel") == ""
    assert router.consume("chat", "Hello\n") == "Hello\n"
    assert router.consume("chat", "Hello\nWorld", final=True) == "World"


def test_multiple_cores_keep_their_own_state() -> None:
    first, second = _core("iroh_", "iroh"), _core("ygg_", "ygg")
    first.tools.mark_announced("chat", "id:c1")
    assert second.tools.is_announced("chat", "id:c1") is False
    assert first.platform_name != second.platform_name


@pytest.mark.parametrize(
    "field,value",
    [
        ("platform_name", ""),
        ("label", ""),
        ("hint", ""),
        ("tool_prefix", ""),
        ("stream_source", None),
    ],
)
def test_missing_platform_value_is_rejected(field, value) -> None:
    kwargs = {
        "platform_name": "iroh",
        "label": "Iroh",
        "hint": "hint",
        "tool_prefix": "iroh_",
        "stream_source": lambda adapter, session: None,
        "clarify_skip": "s",
        "clarify_cancel": "c",
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        ChannelCore(**kwargs)


def test_registration_refuses_a_missing_hermes_symbol() -> None:
    with pytest.raises(RegistrationError, match="missing_symbol"):
        validate_registration(
            api=SimpleNamespace(),
            required_symbols=("missing_symbol",),
        )


def test_registration_refuses_bad_requirements_or_config() -> None:
    api = SimpleNamespace(register_platform=object())
    with pytest.raises(RegistrationError, match="requirements"):
        validate_registration(
            api=api, required_symbols=("register_platform",), requirements_ok=False
        )
    with pytest.raises(RegistrationError, match="configuration"):
        validate_registration(
            api=api, required_symbols=("register_platform",), config_ok=False
        )


def test_session_source_comes_from_the_plugin_resolver() -> None:
    core = _core()
    assert core.session_source(None, FakeSession("c1")) == {"source": "c1"}

    def boom(adapter, session):
        raise RuntimeError("no")

    broken = ChannelCore(
        platform_name="iroh",
        label="Iroh",
        hint="hint",
        tool_prefix="iroh_",
        stream_source=boom,
        clarify_skip="s",
        clarify_cancel="c",
    )
    assert broken.session_source(None, FakeSession()) is None


def test_guarded_hermes_lookups_degrade(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "gateway", None)
    runner = SimpleNamespace(
        _session_key_for_source=lambda source: "key",
        _resident_agent_for=lambda key: "agent",
    )
    adapter = SimpleNamespace(gateway_runner=runner)
    assert live_agent(adapter, {"source": "x"}) == "agent"
    assert _execution_payload() is None


@pytest.mark.asyncio
async def test_send_clarify_renders_a_card_and_returns_success() -> None:
    core = _core()
    session = FakeSession()
    adapter = _adapter(core, {"chat": session})
    core.ui.bind(session, "hermes")
    result = await adapter.send_clarify("chat", "Pick", ["a", "b"], "cl1", "sk")
    assert result.success is True
    assert session.frames
    core.ui.cancel_all()
    await asyncio.sleep(0)
