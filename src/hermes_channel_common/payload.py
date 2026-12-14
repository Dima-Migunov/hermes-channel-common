"""Bounded, redacted payloads for transport and client frames.

Nothing here raises for an unsupported value: non-finite floats and unknown
objects become markers, and oversize data is clipped or replaced. The only
explicit rejection is a value that cannot be JSON-encoded at all (``json_size``
with a non-finite float), which callers treat as unmeasurable.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any, Optional

TOOL_ARG_MAX_BYTES = 15 * 1024
TOOL_ARG_STRING_MAX = 2048
TOOL_ARG_KEYS_MAX = 24
TOOL_ARG_ITEMS_MAX = 24
TOOL_ARG_DEPTH_MAX = 4
TOOL_ARG_UI_MAX_BYTES = 250 * 1024
TOOL_ARG_UI_STRING_MAX = 200 * 1024
TOOL_ARG_UI_KEYS_MAX = 256
TOOL_ARG_UI_ITEMS_MAX = 256
TOOL_ARG_UI_DEPTH_MAX = 16

SECRET_MARKER = "[redacted]"
OMITTED_MARKER = "[omitted]"
TRUNCATED_MARKER = "[truncated]"
UNSUPPORTED_MARKER = "[unsupported]"
CLIP_MARKER = "\u2026"

_SECRET_KEY_PARTS = (
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "access_key",
    "client_secret",
    "session_key",
    "ticket",
)

# Payload-shaped keys are not needed for a tooltip and may contain whole files
# or binary data.
OMIT_KEYS = frozenset(
    {
        "content",
        "file_content",
        "new_content",
        "old_content",
        "new_str",
        "old_str",
        "new_string",
        "old_string",
        "new_text",
        "old_text",
        "file_text",
        "text_content",
        "patch",
        "diff",
        "data",
        "body",
        "stdin",
        "base64",
        "blob",
        "bytes",
        "image",
        "image_data",
        "audio",
        "video",
        "file",
        "files",
        "attachments",
        "ticket",
    }
)

_SECRET_VALUE_PATTERNS = (
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|authorization|bearer)"
        r"\b\s*[:=]\s*[\"']?[A-Za-z0-9_\-./+=]{8,}"
    ),
    re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
)


def is_secret_key(name: str) -> bool:
    normalized = str(name).lower().replace("-", "_")
    return any(part in normalized for part in _SECRET_KEY_PARTS)


def clip_utf8(text: str, limit: int) -> str:
    """Cut at a valid UTF-8 boundary and mark the result when it was clipped."""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", "ignore") + CLIP_MARKER


def redact_secret_values(text: str) -> str:
    for pattern in _SECRET_VALUE_PATTERNS:
        text = pattern.sub(SECRET_MARKER, text)
    return text


def json_size(value: Any) -> int:
    """Compact UTF-8 JSON size; rejects non-finite floats instead of guessing."""
    return len(
        json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    )


def bound_tool_value(
    value: Any,
    depth: int,
    modified: list[bool],
    preserved_omit_keys: frozenset[str] = frozenset(),
    *,
    ui_mode: bool = False,
) -> Any:
    depth_max = TOOL_ARG_UI_DEPTH_MAX if ui_mode else TOOL_ARG_DEPTH_MAX
    string_max = TOOL_ARG_UI_STRING_MAX if ui_mode else TOOL_ARG_STRING_MAX
    keys_max = TOOL_ARG_UI_KEYS_MAX if ui_mode else TOOL_ARG_KEYS_MAX
    items_max = TOOL_ARG_UI_ITEMS_MAX if ui_mode else TOOL_ARG_ITEMS_MAX
    if depth > depth_max:
        modified[0] = True
        return TRUNCATED_MARKER
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        modified[0] = True
        return UNSUPPORTED_MARKER
    if isinstance(value, str):
        clipped = clip_utf8(value, string_max)
        redacted = redact_secret_values(clipped)
        if redacted != value:
            modified[0] = True
        return redacted
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= keys_max:
                modified[0] = True
                break
            name = str(key)[:128]
            normalized = name.lower().replace("-", "_")
            preserve = ui_mode or (depth == 0 and normalized in preserved_omit_keys)
            if normalized in OMIT_KEYS and not preserve:
                result[name] = OMITTED_MARKER
                modified[0] = True
            elif is_secret_key(name):
                result[name] = SECRET_MARKER
                modified[0] = True
            else:
                result[name] = bound_tool_value(
                    item,
                    depth + 1,
                    modified,
                    preserved_omit_keys,
                    ui_mode=ui_mode,
                )
        return result
    if isinstance(value, (list, tuple)):
        result_list = []
        for index, item in enumerate(value):
            if index >= items_max:
                modified[0] = True
                break
            result_list.append(
                bound_tool_value(
                    item,
                    depth + 1,
                    modified,
                    preserved_omit_keys,
                    ui_mode=ui_mode,
                )
            )
        return result_list
    modified[0] = True
    return UNSUPPORTED_MARKER


def bound_tool_arguments(
    arguments: Any,
    tool_name: str = "",
    *,
    tool_prefix: str = "",
    ui_tool_names: frozenset[str] = frozenset(("present", "prompt_user", "render_spec")),
) -> Optional[tuple[dict, bool]]:
    """Return ``(object, modified)`` or None when no safe object can be built."""
    if not isinstance(arguments, Mapping):
        return None
    if tool_prefix and isinstance(tool_name, str) and tool_name.startswith(tool_prefix):
        candidate = tool_name[len(tool_prefix):]
        if candidate in ui_tool_names or candidate == "read_file":
            tool_name = candidate
    preserved = frozenset({"file"}) if tool_name == "read_file" else frozenset()
    ui_mode = tool_name in ui_tool_names
    limit = TOOL_ARG_UI_MAX_BYTES if ui_mode else TOOL_ARG_MAX_BYTES
    modified = [False]
    bounded = bound_tool_value(
        arguments, 0, modified, preserved, ui_mode=ui_mode
    )
    if not isinstance(bounded, dict):
        return None
    # One accounting pass: keep every encoded piece's size, so the truncation
    # loop below never re-serializes the whole object.
    key_sizes: dict[str, int] = {}
    value_sizes: dict[str, int] = {}
    marker_size = json_size(TRUNCATED_MARKER)
    for key in list(bounded):
        try:
            key_size = json_size(key)
            value_size = json_size(bounded[key])
            if value_size > limit:
                bounded[key] = TRUNCATED_MARKER
                value_size = marker_size
                modified[0] = True
        except (TypeError, ValueError):
            return None
        key_sizes[key] = key_size
        value_sizes[key] = value_size
    total = (
        2
        + sum(key_sizes[key] + 1 + value_sizes[key] for key in bounded)
        + max(0, len(bounded) - 1)
    )
    while bounded:
        if total <= limit:
            break
        if (
            ui_mode
            and isinstance(bounded.get("content"), str)
            and bounded["content"] != TRUNCATED_MARKER
        ):
            target = "content"
        elif ui_mode and "components" in bounded and bounded["components"] != TRUNCATED_MARKER:
            target = "components"
        else:
            target, _dropped = bounded.popitem()
            total -= key_sizes.pop(target) + 1 + value_sizes.pop(target)
            if bounded:
                total -= 1
            modified[0] = True
            continue
        total += marker_size - value_sizes[target]
        value_sizes[target] = marker_size
        bounded[target] = TRUNCATED_MARKER
        modified[0] = True
    if not bounded and arguments:
        return None
    return bounded, modified[0]
