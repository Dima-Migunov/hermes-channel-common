"""Tool-call tracking and frame collection."""

from __future__ import annotations

import pytest

from hermes_channel_common import tool_stream
from hermes_channel_common.payload import UNSUPPORTED_MARKER
from hermes_channel_common.tool_stream import (
    TOOL_PENDING_TTL,
    ToolStream,
    file_selector,
    file_selector_matches,
    line_matches_record,
    progress_lines,
    recent_tool_calls,
    tool_call_content_key,
    tool_call_key,
    tool_call_record,
)


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "function": {"name": name, "arguments": arguments}}


def test_prefixed_call_is_stored_unprefixed() -> None:
    record = tool_call_record(_call("c1", "iroh_present", {"a": 1}), "iroh_")
    assert record == {"id": "c1", "name": "present", "arguments": {"a": 1}}


def test_call_with_unparseable_arguments_is_dropped() -> None:
    call = {"id": "c1", "function": {"name": "present", "arguments": "{not json"}}
    assert tool_call_record(call) is None
    assert tool_call_record({"id": "c1", "function": {"name": "present", "arguments": []}}) is None


def test_recent_tool_calls_reads_the_last_user_turn() -> None:
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "tool_calls": [_call("old", "read_file", {"path": "old.md"})]},
        {"role": "user", "content": "second"},
        {"role": "assistant", "tool_calls": [_call("new", "read_file", {"path": "new.md"})]},
    ]
    assert [record["id"] for record in recent_tool_calls(messages)] == ["new"]


def test_keys_are_stable_for_id_and_content() -> None:
    with_id = {"id": "c1", "name": "present", "arguments": {"a": 1}}
    without_id = {"id": "", "name": "present", "arguments": {"a": 1}}
    assert tool_call_key(with_id) == "id:c1"
    assert tool_call_key(without_id) == tool_call_content_key(without_id)
    assert tool_call_content_key(without_id).startswith("args:")


def test_first_sight_is_announced_and_a_repeat_is_not() -> None:
    tracker = ToolStream("iroh_")
    assert tracker.mark_announced("chat", "id:c1") is True
    assert tracker.mark_announced("chat", "id:c1") is False
    assert tracker.is_announced("chat", "id:c1") is True


def test_history_frames_are_emitted_once_in_order() -> None:
    tracker = ToolStream("iroh_")
    history = [
        {"id": "c1", "name": "read_file", "arguments": {"path": "notes.md"}},
        {"id": "c2", "name": "present", "arguments": {"content": "card"}},
    ]
    delta = "📖 Reading notes.md...\npresent...\n"
    frames = tracker.collect_frames("chat", delta, history_records=history)
    assert [frame["id"] for frame in frames] == ["c1", "c2"]
    assert frames[1]["mode"] == "present"
    assert tracker.collect_frames("chat", delta, history_records=history) == []


def test_streamed_deltas_emit_before_the_turn_finishes() -> None:
    tracker = ToolStream()
    record = {"id": "c1", "name": "present", "arguments": {"content": "one"}}
    assert len(tracker.collect_frames("chat", "present...\n", history_records=[record])) == 1
    second = {"id": "c2", "name": "present", "arguments": {"content": "two"}}
    assert len(tracker.collect_frames("chat", "present...\n", history_records=[second])) == 1


def test_partial_call_does_not_block_complete_frames() -> None:
    tracker = ToolStream()
    records = [
        {"id": "bad", "name": "present", "arguments": [1, 2]},
        {"id": "good", "name": "present", "arguments": {"content": "ok"}},
    ]
    frames = tracker.collect_frames("chat", "present...\n", history_records=records)
    assert [frame["id"] for frame in frames] == ["good"]


def test_non_finite_argument_is_a_marker_and_frame_is_flagged() -> None:
    tracker = ToolStream()
    record = {"id": "c1", "name": "present", "arguments": {"value": float("nan")}}
    frame = tracker.collect_frames("chat", "present...\n", history_records=[record])[0]
    assert frame["arguments"]["value"] == UNSUPPORTED_MARKER
    assert frame["truncated"] is True


def test_pending_calls_are_bounded_and_expire(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(tool_stream.time, "monotonic", lambda: now[0])
    tracker = ToolStream("iroh_")
    tracker.remember_tool_call("s1", "c1", "iroh_present", {"content": "x"})
    tracker.remember_tool_call("s1", "c1", "iroh_present", {"content": "x"})
    assert [record["id"] for record in tracker.pending_tool_calls("s1")] == ["c1"]
    now[0] += TOOL_PENDING_TTL + 1
    assert tracker.pending_tool_calls("s1") == []


def test_pending_calls_are_consumed_by_a_frame() -> None:
    tracker = ToolStream("iroh_")
    tracker.remember_tool_call("s1", "c1", "iroh_present", {"content": "x"})
    frames = tracker.collect_frames(
        "chat",
        "present...\n",
        pending_records=tracker.pending_tool_calls("s1"),
        pending_session_id="s1",
    )
    assert frames[0]["name"] == "present"
    assert tracker.pending_tool_calls("s1") == []


def test_release_drops_announcements_and_pending_calls() -> None:
    tracker = ToolStream()
    tracker.mark_announced("chat", "id:c1")
    tracker.remember_tool_call("s1", "c1", "present", {"content": "x"})
    tracker.release("chat", "s1")
    assert tracker.is_announced("chat", "id:c1") is False
    assert tracker.pending_tool_calls("s1") == []


def test_two_trackers_share_no_state() -> None:
    first, second = ToolStream(), ToolStream()
    first.mark_announced("chat", "id:c1")
    assert second.is_announced("chat", "id:c1") is False


def test_progress_lines_strip_blanks() -> None:
    assert progress_lines("  a  \n\n b\n") == ["a", "b"]


def test_single_file_selector_is_parsed() -> None:
    selector = file_selector("📖 Reading notes.md...", "read_file")
    assert selector == "notes.md..."
    assert file_selector_matches("read_file", {"path": "/tmp/notes.md"}, selector)


def test_ambiguous_line_matches_no_record() -> None:
    line = "📖 Reading a.md and Writing b.md..."
    assert not line_matches_record(
        line, {"name": "read_file", "arguments": {"path": "a.md"}}
    )
    assert not line_matches_record(
        line, {"name": "write_file", "arguments": {"path": "b.md"}}
    )


def test_unterminated_selector_matches_a_prefix() -> None:
    selector = file_selector(
        "📖 Reading Справочная система для heavy-lift мор...", "read_file"
    )
    assert selector is not None
    assert file_selector_matches(
        "read_file",
        {"path": "/home/user/Справочная система для heavy-lift морской флот.md"},
        selector,
    )
