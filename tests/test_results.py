"""Compact tool results keep one JSON shape across call sites."""

from __future__ import annotations

import json

from hermes_channel_common.results import error, failure, ok


def test_ok_is_compact_json() -> None:
    assert ok(ticket="abc") == '{"ok":true,"ticket":"abc"}'
    assert json.loads(ok()) == {"ok": True}


def test_error_is_compact_json() -> None:
    assert json.loads(error("timeout")) == {"ok": False, "error": "timeout"}


def test_failure_matches_error_shape() -> None:
    assert failure("cancelled") == {"ok": False, "error": "cancelled"}
