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
        self.frames.append(("emit_tool", args, kwargs))
        return True

    async def emit_tool_wait(self, *args, **kwargs) -> bool:
        self.frames.append(("emit_tool_wait", args, kwargs))
        return True

    async def emit_tool_result(self, *args, **kwargs) -> None:
        self.frames.append(("emit_tool_result", args, kwargs))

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


class FakeApprovalGate:
    def __init__(self) -> None:
        self.resolved: list[tuple] = []
        self.observed: list[tuple] = []

    def resolve_gateway_approval_card(
        self, session_key, choice, request_id, *, actor_id=None
    ):
        self.resolved.append((session_key, choice, request_id, actor_id))
        return 1

    def observe_gateway_settle(self, session_key, request_id, callback):
        self.observed.append((session_key, request_id, callback))
        return True


def _approval_core(gate: FakeApprovalGate) -> ChannelCore:
    core = ChannelCore(
        platform_name="iroh",
        label="Iroh",
        hint="hint",
        tool_prefix="iroh_",
        stream_source=lambda adapter, session: {"user_id": "node-a"},
        clarify_skip="__iroh_skip__",
        clarify_cancel="__iroh_cancel__",
        approval_gateway=lambda: gate,
    )
    return core


def _approval_prompt(**overrides):
    fields = {
        "chat_id": "chat",
        "session_key": "session-key",
        "text": (
            "⚠️ Hermes wants to run a command that needs your OK\n\n"
            "```\nrm -rf /tmp/demo\n```\n\n"
            "Why it was flagged: destructive command"
        ),
        "actions": [("Allow Once", "once", "primary"), ("Deny", "deny", "danger")],
        "request_id": "req1",
        "command": "rm -rf /tmp/demo",
        "description": "destructive command",
        "smart_denied": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


async def _wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition was not reached before the timeout")


@pytest.mark.asyncio
async def test_send_exec_approval_prompt_renders_a_card_and_resolves_the_choice() -> None:
    gate = FakeApprovalGate()
    core = _approval_core(gate)
    session = FakeSession()
    adapter = _adapter(core, {"chat": session})
    core.ui.bind(session, "hermes")

    result = await adapter._send_exec_approval_prompt(_approval_prompt())

    assert result.success is True
    assert result.message_id == "req1"
    tool_frame = next(
        frame for frame in session.frames if frame[0] == "emit_tool"
    )
    call_id, mode, payload = tool_frame[1]
    assert call_id == "req1"
    assert mode == "prompt_user"
    assert payload["question"] == "⚠️ Hermes wants to run a command that needs your OK"
    buttons = next(
        component for component in payload["components"] if component["_type"] == "Col"
    )["children"]
    assert [
        (button["label"], button["_action"]["value"]) for button in buttons
    ] == [("Allow Once", "once"), ("Deny", "deny")]
    assert any(frame[0] == "emit_tool_wait" for frame in session.frames)
    assert gate.observed[0][:2] == ("session-key", "req1")

    pending = next(iter(core.ui.pending.values()))
    assert core.ui.resolve_response(
        session,
        {
            "request_id": pending.request_id,
            "tool_call_id": "req1",
            "response_type": "answer",
            "payload": {"value": "once"},
        },
    )
    await _wait_until(lambda: gate.resolved)

    assert gate.resolved == [("session-key", "once", "req1", "node-a")]
    assert any(frame[0] == "emit_tool_result" for frame in session.frames)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"request_id": None},
        {"actions": []},
        {"session_key": ""},
    ],
)
async def test_send_exec_approval_prompt_fails_so_the_gateway_can_fall_back(
    overrides,
) -> None:
    gate = FakeApprovalGate()
    core = _approval_core(gate)
    session = FakeSession()
    adapter = _adapter(core, {"chat": session})
    core.ui.bind(session, "hermes")

    result = await adapter._send_exec_approval_prompt(_approval_prompt(**overrides))

    assert result.success is False
    assert session.frames == []
    assert core.ui.call_count(session) == 0
    assert gate.resolved == []


@pytest.mark.asyncio
async def test_send_exec_approval_prompt_requires_an_active_stream() -> None:
    gate = FakeApprovalGate()
    core = _approval_core(gate)
    adapter = _adapter(core)

    result = await adapter._send_exec_approval_prompt(_approval_prompt())

    assert result.success is False
    assert core.ui.pending == {}


@pytest.mark.asyncio
async def test_send_exec_approval_prompt_fails_when_ui_frames_are_rejected() -> None:
    gate = FakeApprovalGate()
    core = _approval_core(gate)
    session = FakeSession()
    adapter = _adapter(core, {"chat": session})
    core.ui.bind(session, "hermes")

    async def reject(*_args, **_kwargs):
        return False

    session.emit_tool = reject

    result = await adapter._send_exec_approval_prompt(_approval_prompt())

    assert result.success is False
    assert core.ui.call_count(session) == 0
    assert gate.resolved == []


def test_channel_mixin_overrides_the_base_approval_prompt_for_detection() -> None:
    class BaseWithApproval:
        async def _send_exec_approval_prompt(self, prompt):
            raise AssertionError("base prompt should not run")

        @classmethod
        def supports_exec_approval_buttons(cls) -> bool:
            return (
                cls._send_exec_approval_prompt
                is not BaseWithApproval._send_exec_approval_prompt
            )

    core = _core()
    adapter_class = build_adapter_class(core, BaseWithApproval, "iroh", SendResult)

    assert adapter_class.supports_exec_approval_buttons() is True


@pytest.mark.asyncio
async def test_exec_approval_answer_emits_one_result_even_after_settlement() -> None:
    gate = FakeApprovalGate()
    core = _approval_core(gate)
    session = FakeSession()
    adapter = _adapter(core, {"chat": session})
    core.ui.bind(session, "hermes")

    await adapter._send_exec_approval_prompt(_approval_prompt())
    pending = next(iter(core.ui.pending.values()))
    assert core.ui.resolve_response(
        session,
        {
            "request_id": pending.request_id,
            "tool_call_id": "req1",
            "response_type": "answer",
            "payload": {"value": "deny"},
        },
    )
    await _wait_until(lambda: gate.resolved)
    gate.observed[0][2]("resolved")
    await asyncio.sleep(0.02)

    results = [frame for frame in session.frames if frame[0] == "emit_tool_result"]
    assert len(results) == 1


@pytest.mark.asyncio
async def test_exec_approval_settlement_retires_the_pending_card() -> None:
    gate = FakeApprovalGate()
    core = _approval_core(gate)
    session = FakeSession()
    adapter = _adapter(core, {"chat": session})
    core.ui.bind(session, "hermes")

    result = await adapter._send_exec_approval_prompt(_approval_prompt())
    assert result.success is True
    pending = next(iter(core.ui.pending.values()))

    gate.observed[0][2]("timeout")

    await _wait_until(lambda: core.ui.call_count(session) == 0)
    assert gate.resolved == []
    results = [frame for frame in session.frames if frame[0] == "emit_tool_result"]
    assert results == [
        (
            "emit_tool_result",
            (pending.request_id, "req1", "prompt_user"),
            {},
        )
    ]
