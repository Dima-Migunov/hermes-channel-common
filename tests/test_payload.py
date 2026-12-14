"""Payload safety: bounded, UTF-8-safe, redacted, and never silently wrong."""

from __future__ import annotations

import json

import pytest

from hermes_channel_common.payload import (
    OMITTED_MARKER,
    SECRET_MARKER,
    TOOL_ARG_MAX_BYTES,
    TOOL_ARG_STRING_MAX,
    TRUNCATED_MARKER,
    UNSUPPORTED_MARKER,
    bound_tool_arguments,
    clip_utf8,
    json_size,
    redact_secret_values,
)


def test_json_size_counts_utf8_bytes() -> None:
    value = {"text": "привет"}
    assert json_size(value) == len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    assert json_size(value) > len('{"text":"привет"')


def test_json_size_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        json_size({"value": float("nan")})


def test_clip_utf8_cuts_at_a_character_boundary() -> None:
    clipped = clip_utf8("abé", 3)
    assert clipped == "ab\u2026"
    clipped.encode("utf-8")  # must remain valid UTF-8


def test_clip_utf8_leaves_text_within_limit_unchanged() -> None:
    assert clip_utf8("hello", 10) == "hello"


def test_redact_secret_values_in_text() -> None:
    assert redact_secret_values("token=abcdefghijk") == SECRET_MARKER
    assert redact_secret_values("use sk-abcdefghijk now") == f"use {SECRET_MARKER} now"


def test_credential_key_is_redacted_and_flagged() -> None:
    bounded, modified = bound_tool_arguments({"api_key": "value", "path": "a"})
    assert bounded == {"api_key": SECRET_MARKER, "path": "a"}
    assert modified is True


def test_bookkeeping_key_is_omitted_in_an_ordinary_payload() -> None:
    bounded, modified = bound_tool_arguments({"content": "whole file", "path": "a"})
    assert bounded == {"content": OMITTED_MARKER, "path": "a"}
    assert modified is True


def test_bookkeeping_key_is_preserved_for_a_client_payload() -> None:
    bounded, _modified = bound_tool_arguments({"content": "card text"}, "prompt_user")
    assert bounded == {"content": "card text"}


def test_ui_arguments_use_their_own_string_limit() -> None:
    value = "x" * (TOOL_ARG_STRING_MAX + 10)
    ordinary, ordinary_modified = bound_tool_arguments({"text": value}, "read_file")
    ui, ui_modified = bound_tool_arguments({"text": value}, "prompt_user")
    assert ordinary["text"] != value and ordinary_modified is True
    assert ui["text"] == value and ui_modified is False


def test_prefixed_ui_name_uses_ui_limits() -> None:
    value = "x" * (TOOL_ARG_STRING_MAX + 10)
    bounded, _modified = bound_tool_arguments(
        {"text": value}, "iroh_present", tool_prefix="iroh_"
    )
    assert bounded["text"] == value


def test_non_mapping_arguments_are_dropped() -> None:
    assert bound_tool_arguments(None) is None
    assert bound_tool_arguments(["not", "a", "mapping"]) is None


def test_oversized_tree_is_bounded_and_flagged() -> None:
    arguments = {f"key{index}": "x" * 2000 for index in range(20)}
    bounded, modified = bound_tool_arguments(arguments)
    assert modified is True
    assert json_size(bounded) <= TOOL_ARG_MAX_BYTES


def test_depth_limit_replaces_excess() -> None:
    nested: dict = {"leaf": "ok"}
    for _ in range(8):
        nested = {"child": nested}
    bounded, modified = bound_tool_arguments(nested)
    assert modified is True
    assert TRUNCATED_MARKER in json.dumps(bounded)


def test_non_finite_float_becomes_a_marker() -> None:
    bounded, modified = bound_tool_arguments({"value": float("inf")})
    assert bounded == {"value": UNSUPPORTED_MARKER}
    assert modified is True


def test_unserializable_object_becomes_a_marker() -> None:
    bounded, modified = bound_tool_arguments({"value": object()})
    assert bounded == {"value": UNSUPPORTED_MARKER}
    assert modified is True
