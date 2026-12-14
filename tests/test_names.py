"""Tool names carry the plugin prefix on the wire boundary only."""

from __future__ import annotations

import pytest

from hermes_channel_common.names import (
    OWNED_TOOL_NAMES,
    UI_TOOL_NAMES,
    base_tool_name,
    registered_tool_name,
)


@pytest.mark.parametrize("prefix", ["iroh_", "ygg_", "other_"])
@pytest.mark.parametrize("name", ["present", "prompt_user", "render_spec", "serve_files"])
def test_registered_and_base_names_round_trip(prefix: str, name: str) -> None:
    registered = registered_tool_name(name, prefix)
    assert registered == f"{prefix}{name}"
    assert base_tool_name(registered, prefix) == name


def test_unknown_names_are_unchanged() -> None:
    assert registered_tool_name("read_file", "iroh_") == "read_file"
    assert base_tool_name("read_file", "iroh_") == "read_file"
    assert base_tool_name("iroh_read_file", "iroh_") == "iroh_read_file"


def test_non_string_name_is_returned_unchanged() -> None:
    assert base_tool_name(None, "iroh_") is None


def test_owned_names_cover_ui_and_file_delivery() -> None:
    assert OWNED_TOOL_NAMES == frozenset((*UI_TOOL_NAMES, "serve_files"))
