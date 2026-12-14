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
    clarify_answer,
    clarify_prompt_payload,
    run_clarify,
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
