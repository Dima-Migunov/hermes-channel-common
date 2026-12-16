"""Interactive UI sessions: bindings, routing, waiting, and the clarify bridge."""

from __future__ import annotations

import asyncio
import json

import pytest

from hermes_channel_common import ui_sessions
from hermes_channel_common.tool_stream import ToolStream
from hermes_channel_common.ui_sessions import (
    CLARIFY_CANCEL_VALUE,
    CLARIFY_SKIP_VALUE,
    UISessions,
    approval_choice,
    approval_prompt_payload,
    clarify_answer,
    clarify_prompt_payload,
    observe_exec_approval_settle,
    resolve_exec_approval,
    run_clarify,
    run_exec_approval,
    gateway_approval,
)


class FakeSession:
    def __init__(self, chat_id: str = "chat") -> None:
        self.chat_id = chat_id
        self.terminal = False
        self.cancelled = False
        self.tool_frames: list[tuple] = []
        self.tool_results: list[tuple] = []
        self.registered: list[tuple] = []

    async def emit_tool(self, *args, **kwargs):
        self.tool_frames.append((args, kwargs))
        return True

    async def emit_tool_wait(self, *args, **kwargs):
        self.tool_frames.append((args, kwargs))
        return True

    async def emit_tool_result(self, *args, **kwargs):
        self.tool_results.append(args)

    def register_ui_call(self, request_id, tool_call_id, mode):
        self.registered.append((request_id, tool_call_id, mode))
        return True


def _ui() -> tuple[UISessions, FakeSession]:
    tracker = ToolStream("iroh_")
    ui = UISessions(tracker)
    session = FakeSession()
    ui.bind(session, "hermes")
    return ui, session


def test_binding_an_existing_key_replaces_it() -> None:
    ui = UISessions(ToolStream())
    first, second = FakeSession("one"), FakeSession("two")
    ui.bind(first, "key")
    ui.bind(second, "key")
    assert ui.find("key") is second


def test_lookup_after_unbinding_reports_none() -> None:
    ui, session = _ui()
    ui.unbind(session)
    assert ui.find("hermes") is None


def test_finishing_a_call_removes_it() -> None:
    ui, session = _ui()
    pending = ui.begin_call(session, "hermes", "c1", "prompt_user")
    assert pending is not None
    ui.finish_call(pending, None)
    assert ui.call_count(session) == 0


def test_cancelling_a_sessions_calls_leaves_other_sessions_alone() -> None:
    ui = UISessions(ToolStream())
    first, second = FakeSession("one"), FakeSession("two")
    ui.bind(first, "h1")
    ui.bind(second, "h2")
    first_pending = ui.begin_call(first, "h1", "c1", "prompt_user")
    second_pending = ui.begin_call(second, "h2", "c2", "prompt_user")
    assert first_pending is not None and second_pending is not None
    ui.cancel_session(first)
    assert ui.call_count(first) == 0
    assert ui.call_count(second) == 1


@pytest.mark.asyncio
async def test_client_answer_resolves_the_waiting_call_once() -> None:
    ui, session = _ui()
    pending, failure_json = await ui.begin_wait(
        "prompt_user", {"question": "q"}, {"session_id": "hermes", "tool_call_id": "c1"}
    )
    assert pending is not None and failure_json == ""
    frame = {
        "request_id": pending.request_id,
        "tool_call_id": "c1",
        "response_type": "answer",
        "payload": {"value": "yes"},
    }
    assert ui.resolve_response(session, frame) is True
    assert ui.resolve_response(session, frame) is False
    assert json.loads(await ui.await_wait(pending)) == {"value": "yes"}
    assert ui.call_count(session) == 0


@pytest.mark.asyncio
async def test_unknown_response_is_discarded() -> None:
    ui, session = _ui()
    pending, _ = await ui.begin_wait(
        "prompt_user", {"question": "q"}, {"session_id": "hermes", "tool_call_id": "c1"}
    )
    assert pending is not None
    assert (
        ui.resolve_response(
            session,
            {
                "request_id": "nope",
                "tool_call_id": "c1",
                "response_type": "answer",
                "payload": {},
            },
        )
        is False
    )
    assert ui.call_count(session) == 1
    assert session.tool_results == []
    ui.finish_call(pending, None)


@pytest.mark.asyncio
async def test_wait_times_out_and_leaves_the_registry(monkeypatch) -> None:
    ui, session = _ui()
    monkeypatch.setattr(ui_sessions, "UI_PENDING_TIMEOUT", 0.01)
    pending, _ = await ui.begin_wait(
        "prompt_user", {"question": "q"}, {"session_id": "hermes", "tool_call_id": "c1"}
    )
    assert pending is not None
    assert json.loads(await ui.await_wait(pending)) == {"ok": False, "error": "timeout"}
    assert ui.call_count(session) == 0


@pytest.mark.asyncio
async def test_cancellation_during_the_wait() -> None:
    ui, session = _ui()
    pending, _ = await ui.begin_wait(
        "prompt_user", {"question": "q"}, {"session_id": "hermes", "tool_call_id": "c1"}
    )
    assert pending is not None
    ui.cancel_call(session, "c1")
    assert json.loads(await ui.await_wait(pending)) == {"ok": False, "error": "cancelled"}


@pytest.mark.asyncio
async def test_present_writes_once_and_never_waits() -> None:
    ui, session = _ui()
    record = {"content": "card"}
    ui.tool_stream.remember_tool_call("hermes", "c1", "iroh_present", record)
    context = {"session_id": "hermes", "tool_call_id": "c1"}
    assert await ui.present(record, context) == ""
    assert len(session.tool_frames) == 1
    assert await ui.present(record, context) == "frame_rejected"
    assert len(session.tool_frames) == 1


def test_registries_are_instance_owned() -> None:
    first = UISessions(ToolStream("iroh_"))
    second = UISessions(ToolStream("ygg_"))
    session = FakeSession()
    first.bind(session, "hermes")
    first.begin_call(session, "hermes", "c1", "prompt_user")
    assert second.call_count(session) == 0
    assert second.find("hermes") is None


def test_clarify_payload_with_choices() -> None:
    payload = clarify_prompt_payload("Pick one", ["a", "b"], False)
    form = payload["components"][0]
    radio = form["children"][0]
    assert radio["_type"] == "RadioGroup"
    assert radio["defaultValue"] == "a"
    assert [option["value"] for option in radio["options"]] == ["a", "b"]
    assert [child["label"] for child in form["children"] if child["_type"] == "Button"] == [
        "Send",
        "Skip",
        "Cancel",
    ]


def test_clarify_payload_without_choices_is_free_text() -> None:
    payload = clarify_prompt_payload("Explain", None, False)
    assert payload["components"][0]["children"][0] == {
        "_type": "Input",
        "name": "q0",
        "required": True,
    }


def test_clarify_payload_multi_select() -> None:
    payload = clarify_prompt_payload("Pick many", ["a", "b"], True)
    control = payload["components"][0]["children"][0]
    assert control["_type"] == "CheckboxGroup"
    assert control["required"] is False


def test_clarify_answer_skip_and_cancel() -> None:
    assert clarify_answer({"value": CLARIFY_SKIP_VALUE}, False) == "\x00skipped"
    assert clarify_answer({"value": CLARIFY_CANCEL_VALUE}, False) == "\x00cancelled"


def test_clarify_answer_free_text_and_multi_select() -> None:
    assert clarify_answer({"value": {"q0": "a", "q0_other": " custom "}}, False) == "custom"
    assert clarify_answer({"value": {"q0": "a"}}, False) == "a"
    assert clarify_answer({"value": ["a", "b"]}, True) == '["a", "b"]'


def test_approval_payload_renders_header_body_and_action_buttons() -> None:
    payload = approval_prompt_payload(
        "⚠️ Hermes wants to run a command that needs your OK\n\n"
        "```\nrm -rf /tmp/demo\n```\n\n"
        "Why it was flagged: destructive command",
        [
            ("Allow Once", "once", "primary"),
            ("Allow Session", "session", ""),
            ("Deny", "deny", "danger"),
        ],
    )

    assert payload["question"] == "⚠️ Hermes wants to run a command that needs your OK"
    markdown = next(
        component
        for component in payload["components"]
        if component["_type"] == "Markdown"
    )
    assert "rm -rf /tmp/demo" in markdown["value"]
    assert "Why it was flagged: destructive command" in markdown["value"]
    buttons = next(
        component for component in payload["components"] if component["_type"] == "Col"
    )["children"]
    assert [
        (button["label"], button["_action"], button.get("buttonStyle"))
        for button in buttons
    ] == [
        ("Allow Once", {"type": "answer", "value": "once"}, "primary"),
        ("Allow Session", {"type": "answer", "value": "session"}, "secondary"),
        ("Deny", {"type": "answer", "value": "deny"}, "danger"),
    ]


def test_approval_choice_only_accepts_an_offered_string() -> None:
    assert approval_choice({"value": "once"}, {"once", "deny"}) == "once"
    assert approval_choice({"value": "always"}, {"once", "deny"}) is None
    assert approval_choice({"value": {"choice": "once"}}, {"once"}) is None
    assert approval_choice({"ok": False, "error": "timeout"}, {"once"}) is None
    assert approval_choice(None, {"once"}) is None


@pytest.mark.asyncio
async def test_run_exec_approval_resolves_the_offered_choice(monkeypatch) -> None:
    ui, session = _ui()
    resolved: list[tuple] = []

    def fake_resolve(session_key, choice, request_id, *, actor_id=None, gateway=None):
        resolved.append((session_key, choice, request_id, actor_id, gateway))
        return 1

    monkeypatch.setattr(ui_sessions, "resolve_exec_approval", fake_resolve)
    pending = ui.begin_call(session, "hermes", "req1", "prompt_user")
    assert pending is not None
    pending.future.set_result({"value": "once"})

    await run_exec_approval(
        ui, pending, "session-key", "req1", {"once", "deny"}, actor_id="node-a"
    )

    assert resolved == [("session-key", "once", "req1", "node-a", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"value": "always"},
        {"ok": False, "error": "timeout"},
        {"value": {"choice": "once"}},
        None,
    ],
)
async def test_run_exec_approval_ignores_unoffered_or_failed_answers(
    monkeypatch, payload
) -> None:
    ui, session = _ui()
    resolved: list[tuple] = []

    def fake_resolve(session_key, choice, request_id, *, actor_id=None, gateway=None):
        resolved.append((session_key, choice, request_id))
        return 1

    monkeypatch.setattr(ui_sessions, "resolve_exec_approval", fake_resolve)
    pending = ui.begin_call(session, "hermes", "req1", "prompt_user")
    assert pending is not None
    pending.future.set_result(payload)

    await run_exec_approval(ui, pending, "session-key", "req1", {"once", "deny"})

    assert resolved == []


def test_resolve_exec_approval_uses_the_card_resolver_with_actor() -> None:
    calls: list[tuple] = []

    class FakeGate:
        def resolve_gateway_approval_card(
            self, session_key, choice, request_id, *, actor_id=None
        ):
            calls.append((session_key, choice, request_id, actor_id))
            return 1

    count = resolve_exec_approval(
        "session-key", "once", "req1", actor_id="node-a", gateway=FakeGate
    )

    assert count == 1
    assert calls == [("session-key", "once", "req1", "node-a")]


def test_resolve_exec_approval_falls_back_to_the_legacy_resolver() -> None:
    calls: list[tuple] = []

    class FakeGate:
        def resolve_gateway_approval(self, session_key, choice, request_id=None):
            calls.append((session_key, choice, request_id))
            return 1

    count = resolve_exec_approval(
        "session-key", "deny", "req1", gateway=FakeGate
    )

    assert count == 1
    assert calls == [("session-key", "deny", "req1")]


def test_observe_exec_approval_settle_uses_the_observer_when_present() -> None:
    calls: list[tuple] = []

    def observer(reason):
        calls.append(reason)

    class FakeGate:
        def observe_gateway_settle(self, session_key, request_id, callback):
            calls.append((session_key, request_id, callback))
            return True

    registered = observe_exec_approval_settle(
        "session-key", "req1", observer, gateway=FakeGate
    )

    assert registered is True
    assert calls == [("session-key", "req1", observer)]


def test_observe_exec_approval_settle_degrades_without_hermes() -> None:
    assert (
        observe_exec_approval_settle(
            "session-key", "req1", lambda reason: None, gateway=object
        )
        is False
    )
    assert callable(gateway_approval)


@pytest.mark.asyncio
async def test_run_clarify_resolves_the_native_call(monkeypatch) -> None:
    ui, session = _ui()
    resolved: list[tuple[str, str]] = []
    monkeypatch.setattr(ui_sessions, "resolve_clarify", lambda cid, answer, gateway=None: resolved.append((cid, answer)))
    pending = ui.begin_call(session, "hermes", "cl1", "prompt_user")
    assert pending is not None
    pending.future.set_result({"value": "yes"})
    await run_clarify(ui, pending, "cl1", False)
    assert resolved == [("cl1", "yes")]


@pytest.mark.asyncio
async def test_retiring_a_clarify_card_resolves_it(monkeypatch) -> None:
    ui, session = _ui()
    pending, _ = await ui.begin_wait(
        "prompt_user", {"question": "q"}, {"session_id": "hermes", "tool_call_id": "cl1"}
    )
    assert pending is not None
    await ui_sessions.retire_clarify(ui, session, "cl1")
    assert session.tool_results == [(pending.request_id, "cl1", "prompt_user")]
    assert ui.call_count(session) == 0


@pytest.mark.asyncio
async def test_run_clarify_cancels_on_a_failed_answer(monkeypatch) -> None:
    ui, session = _ui()
    resolved: list[tuple[str, str]] = []
    monkeypatch.setattr(ui_sessions, "resolve_clarify", lambda cid, answer, gateway=None: resolved.append((cid, answer)))
    pending = ui.begin_call(session, "hermes", "cl1", "prompt_user")
    assert pending is not None
    pending.future.set_result({"ok": False, "error": "timeout"})
    await run_clarify(ui, pending, "cl1", False)
    assert resolved == [("cl1", "\x00cancelled")]
