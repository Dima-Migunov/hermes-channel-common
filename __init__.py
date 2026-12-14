"""Hermes channel-common plugin entry point.

The plugin install exists so PM publishes ``hermes_channel_common`` into the
shared uv workspace; the plugin itself registers nothing.
"""

from __future__ import annotations

from typing import Any


def register(ctx: Any) -> None:
    return None
