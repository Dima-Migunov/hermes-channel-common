"""Tool-call records, matching, and frame collection (Hermes-free)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any, Optional

from .metadata import read_field
from .names import UI_TOOL_NAMES, base_tool_name
from .payload import TOOL_ARG_DEPTH_MAX, bound_tool_arguments, redact_secret_values

TOOL_MATCH_PREFIX = 24
TOOL_MATCH_MIN = 8
TOOL_ANNOUNCED_MAX = 256
TOOL_HISTORY_MESSAGES = 12
TOOL_PENDING_MAX = 32
TOOL_PENDING_TTL = 300.0
TOOL_FRAME_ID_MAX = 128

TOOL_FRAME_DEBUG_VALUES = frozenset({"1", "true", "yes", "on"})
TOOL_FRAME_DEBUG_CANDIDATES_MAX = 8
TOOL_FRAME_DEBUG_TOKEN_MAX = 128
_DIAGNOSTIC_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")


class FrameDebug:
    """Opt-in, content-free tool-frame diagnostics on a plugin logger."""

    def __init__(self, logger: Any, env_name: str, label: str = "tool-frames") -> None:
        self.logger = logger
        self.env_name = env_name
        self.label = label

    def enabled(self) -> bool:
        return (
            os.environ.get(self.env_name, "").strip().lower()
            in TOOL_FRAME_DEBUG_VALUES
        )

    def token(self, value: Any) -> str:
        if not isinstance(value, str) or not value:
            return "-"
        safe = "".join(
            character
            if character.isprintable() and not character.isspace()
            else "_"
            for character in value
        )
        return safe[:TOOL_FRAME_DEBUG_TOKEN_MAX] or "-"

    def stream(self, value: Any) -> str:
        if not self.enabled():
            return "-"
        if not isinstance(value, str) or not value:
            return "-"
        digest = hashlib.sha256(value.encode("utf-8", errors="replace"))
        return digest.hexdigest()[:12]

    def identifier(self, value: Any, private: tuple[Any, ...] = ()) -> str:
        if not self.enabled():
            return "-"
        if not isinstance(value, str) or not value:
            return "-"
        if any(isinstance(item, str) and item and value == item for item in private):
            return self.stream(value)
        if redact_secret_values(value) != value:
            return self.stream(value)
        if len(value) > TOOL_FRAME_DEBUG_TOKEN_MAX:
            return self.stream(value)
        if _DIAGNOSTIC_IDENTIFIER_RE.fullmatch(value) is None:
            return self.stream(value)
        return value

    def log(self, event: str, **fields: Any) -> None:
        if not self.enabled():
            return
        parts = [f"event={self.token(event)}"]
        for key, value in fields.items():
            if isinstance(value, bool):
                rendered = "1" if value else "0"
            elif isinstance(value, (int, float)):
                rendered = str(value)
            elif isinstance(value, str):
                rendered = self.token(value)
            else:
                continue
            parts.append(f"{key}={rendered}")
        self.logger.debug("%s debug: %s", self.label, " ".join(parts))

_FILE_TOOL_NAMES = frozenset({"read_file", "write_file"})
_READ_PATH_KEYS = ("path", "file", "filepath", "file_path")
_FILE_MARKER_RE = re.compile(
    r"^\s*(?:[^\w\s]+(?:\s*[^\w\s]+)*\s*)?"
    r"(read_file|write_file|Reading|Writing)(?![A-Za-z0-9_])"
)
_READ_LINE_SUFFIX_RE = re.compile(r"\s+L\d+(?:-\d+)?$")
_PRESENT_PROGRESS_RE = re.compile(r"\bpresent(?:\.\.\.|…)(?:\s|$)")


def _reject_json_constant(value: str) -> None:
    """Reject non-finite JSON constants that Python accepts by default."""
    raise ValueError(f"non-finite JSON constant: {value}")


def oneline_text(text: str) -> str:
    return " ".join(str(text).split())


def agent_history(agent: Any) -> list:
    best: list = []
    for name in (
        "_session_messages",
        "messages",
        "_messages",
        "conversation_history",
        "_conversation_history",
        "history",
    ):
        value = read_field(agent, name)
        if isinstance(value, list) and len(value) > len(best):
            best = value
    return best


def tool_call_record(call: Any, tool_prefix: str = "") -> Optional[dict]:
    function = read_field(call, "function")
    name = read_field(function, "name")
    if name is None:
        name = read_field(call, "name", "tool_name")
    raw_arguments = read_field(function, "arguments")
    if raw_arguments is None:
        raw_arguments = read_field(call, "arguments", "args")
    if isinstance(raw_arguments, str):
        try:
            raw_arguments = json.loads(
                raw_arguments, parse_constant=_reject_json_constant
            )
        except (TypeError, ValueError, RecursionError):
            return None
    if not isinstance(raw_arguments, Mapping):
        return None
    if not isinstance(name, str) or not name:
        return None
    identifier = read_field(call, "id", "tool_call_id")
    return {
        "id": identifier if isinstance(identifier, str) else "",
        "name": base_tool_name(name, tool_prefix) if tool_prefix else name,
        "arguments": dict(raw_arguments),
    }


def recent_tool_calls(messages: list, tool_prefix: str = "") -> list[dict]:
    records: list[dict] = []
    start = max(0, len(messages) - TOOL_HISTORY_MESSAGES)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, Mapping) and message.get("role") == "user":
            start = max(start, index + 1)
            break
    for message in messages[start:]:
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        calls = read_field(message, "tool_calls")
        if not isinstance(calls, (list, tuple)):
            continue
        for call in calls:
            record = tool_call_record(call, tool_prefix)
            if record is not None:
                records.append(record)
    return records


def argument_strings(value: Any, depth: int = 0) -> list[str]:
    if depth > TOOL_ARG_DEPTH_MAX:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        strings: list[str] = []
        for item in value.values():
            strings.extend(argument_strings(item, depth + 1))
            if len(strings) >= 16:
                break
        return strings[:16]
    if isinstance(value, (list, tuple)):
        strings = []
        for item in value:
            strings.extend(argument_strings(item, depth + 1))
            if len(strings) >= 16:
                break
        return strings[:16]
    return []


def line_matches_arguments(
    line: str, arguments: Mapping, strings: Optional[list[str]] = None
) -> bool:
    normalized_line = oneline_text(line)
    if not normalized_line:
        return False
    for value in strings if strings is not None else argument_strings(arguments):
        normalized = oneline_text(value)
        if len(normalized) < TOOL_MATCH_MIN:
            continue
        if normalized[:TOOL_MATCH_PREFIX] in normalized_line:
            return True
    return False


def normalized_path(value: str) -> str:
    return value.strip().replace("\\", "/")


def leading_file_marker(text: str) -> Optional[str]:
    match = _FILE_MARKER_RE.match(text)
    return match.group(1) if match is not None else None


def raw_file_selector(tail: str) -> Optional[str]:
    tail = tail.strip()
    if tail.startswith("("):
        body = tail[1:].strip()
        close = re.search(r"\)\s*(?:\.\.\.|…)?\s*$", body)
        if close is not None:
            body = body[: close.start()].strip()
        if body.startswith("{"):
            try:
                decoded = json.loads(body, parse_constant=_reject_json_constant)
            except (TypeError, ValueError, RecursionError):
                decoded = None
            if isinstance(decoded, Mapping):
                path = decoded.get("path")
                if isinstance(path, str):
                    return path
        path_match = re.search(
            r"\bpath\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^,}\s]+))",
            body,
        )
        if path_match is not None:
            return next(
                (group for group in path_match.groups() if group is not None),
                None,
            )
    tail = tail.lstrip(":= ")
    if tail[:1] in ("'", '"'):
        end = tail.find(tail[0], 1)
        if end > 0:
            return tail[1:end]
    return tail or None


def file_selector(line: str, operation: str) -> Optional[str]:
    text = oneline_text(line)
    marker_match = _FILE_MARKER_RE.match(text)
    if marker_match is None:
        return None
    marker = marker_match.group(1)
    tail = text[marker_match.end() :].strip()
    if marker in _FILE_TOOL_NAMES:
        return raw_file_selector(tail)
    label = "Reading" if operation == "read_file" else "Writing"
    if marker != label:
        return None
    return tail.lstrip(": ").strip() or None


def clean_file_selector(selector: str, operation: str) -> tuple[str, bool]:
    visible = selector.strip()
    if operation == "read_file":
        visible = _READ_LINE_SUFFIX_RE.sub("", visible).rstrip()
    truncated = visible.endswith(("...", "…"))
    if truncated:
        marker_length = 1 if visible.endswith("…") else 3
        visible = visible[:-marker_length].rstrip()
    if operation == "read_file":
        visible = _READ_LINE_SUFFIX_RE.sub("", visible).rstrip()
    if len(visible) >= 2 and visible[0] == visible[-1] and visible[0] in ("'", '"'):
        visible = visible[1:-1]
    return visible, truncated


def file_selector_matches(operation: str, arguments: Mapping, selector: str) -> bool:
    visible, truncated = clean_file_selector(selector, operation)
    if len(visible) < TOOL_MATCH_MIN:
        return False
    visible = normalized_path(visible)
    keys = _READ_PATH_KEYS if operation == "read_file" else ("path",)
    for key in keys:
        value = arguments.get(key)
        if not isinstance(value, str):
            continue
        path = normalized_path(value)
        if not path:
            continue
        if operation == "write_file":
            if path.startswith(visible):
                return True
            continue
        if "/" not in visible:
            basename = path.rsplit("/", 1)[-1]
            matches = basename.startswith(visible) if truncated else basename == visible
            if matches:
                return True
        else:
            matches = path.startswith(visible) if truncated else path == visible
            if matches:
                return True
    return False


def line_matches_record(
    line: str, record: Mapping, strings: Optional[list[str]] = None
) -> bool:
    name = record.get("name")
    arguments = record.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, Mapping):
        return False
    text = oneline_text(line)
    marker = leading_file_marker(text)
    if marker in _FILE_TOOL_NAMES:
        if name != marker:
            return False
        selector = file_selector(text, name)
        return selector is not None and file_selector_matches(name, arguments, selector)
    if marker == "Writing":
        if name != "write_file":
            return False
        selector = file_selector(text, name)
        return selector is not None and file_selector_matches(name, arguments, selector)
    if marker == "Reading":
        if name == "read_file":
            selector = file_selector(text, name)
            return selector is not None and file_selector_matches(name, arguments, selector)
        if name == "web_extract":
            return line_matches_arguments(line, arguments, strings)
        return False
    if name in _FILE_TOOL_NAMES:
        return False
    if name == "present":
        return _PRESENT_PROGRESS_RE.search(text) is not None
    return line_matches_arguments(line, arguments, strings)


def tool_call_key(record: Mapping) -> str:
    identifier = record.get("id")
    if isinstance(identifier, str) and identifier:
        return f"id:{identifier}"
    return tool_call_content_key(record)


def tool_call_content_key(record: Mapping) -> str:
    try:
        encoding = json.dumps(
            record.get("arguments"),
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            default=str,
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError):
        return ""
    digest = hashlib.sha256(
        f"{record.get('name')}\0{encoding}".encode("utf-8")
    ).hexdigest()
    return f"args:{digest}"


def progress_lines(delta: str) -> list[str]:
    return [line.strip() for line in delta.splitlines() if line.strip()]


class ToolStream:
    """Per-instance tool-call state: announcements, history cache, pending calls."""

    def __init__(
        self,
        tool_prefix: str = "",
        ui_tool_names: frozenset[str] = frozenset(UI_TOOL_NAMES),
        debug: Optional[FrameDebug] = None,
        binder: Optional[Any] = None,
    ) -> None:
        self.tool_prefix = tool_prefix
        self.ui_tool_names = ui_tool_names
        self.debug = debug
        self.binder = binder or (
            lambda arguments, name: bound_tool_arguments(
                arguments,
                name,
                tool_prefix=tool_prefix,
                ui_tool_names=ui_tool_names,
            )
        )
        self._announced: dict[str, set[str]] = {}
        self._history_cache: dict[str, tuple[list, tuple, list[dict]]] = {}
        self._pending: dict[str, deque] = {}

    # -- announcements -----------------------------------------------------

    def mark_announced(self, chat_id: str, key: str) -> bool:
        """Return True the first time ``key`` is seen for this stream."""
        if not key:
            return False
        announced = self._announced.setdefault(chat_id, set())
        if key in announced:
            return False
        if len(announced) >= TOOL_ANNOUNCED_MAX:
            announced.clear()
        announced.add(key)
        return True

    def is_announced(self, chat_id: str, key: str) -> bool:
        return key in self._announced.get(chat_id, ())

    def release_tracking(self, chat_id: str) -> None:
        self._announced.pop(chat_id, None)
        self._history_cache.pop(chat_id, None)

    def release(self, chat_id: str, session_id: str = "") -> None:
        """Drop a chat's announcements/history and, when known, its pending calls."""
        self.release_tracking(chat_id)
        if session_id:
            self._pending.pop(session_id, None)

    # -- history -----------------------------------------------------------

    def history_tool_calls(self, chat_id: str, messages: list) -> list[dict]:
        """Return parsed tool calls, re-parsing only when the history changed."""
        last = messages[-1] if messages else None
        calls = read_field(last, "tool_calls") if last is not None else None
        # shortcut: an in-place edit of an old message is invisible here;
        # Hermes appends messages and fills the last message's tool_calls.
        signature = (
            len(messages),
            len(calls) if isinstance(calls, (list, tuple)) else 0,
            id(last),
        )
        cached = self._history_cache.get(chat_id)
        if cached is not None and cached[0] is messages and cached[1] == signature:
            return cached[2]
        records = recent_tool_calls(messages, self.tool_prefix)
        self._history_cache[chat_id] = (messages, signature, records)
        return records

    # -- pending calls -----------------------------------------------------

    def remember_tool_call(
        self,
        session_id: str,
        tool_call_id: str,
        name: str,
        arguments: Any,
    ) -> None:
        """Remember one pre-execution tool call for a later progress line.

        Duplicate call ids are ignored, and each session keeps a bounded,
        expiring queue.
        """
        debug = self.debug
        argument_type = (
            "mapping" if isinstance(arguments, Mapping) else type(arguments).__name__
        )
        call_id = tool_call_id if isinstance(tool_call_id, str) else ""
        private = (session_id,)
        diag_call_id = debug.identifier(call_id, private) if debug else "-"
        diag_tool_name = debug.identifier(name, private) if debug else "-"

        def _log(status: str, reason: str, **extra: Any) -> None:
            if debug is not None:
                debug.log(
                    "hook_capture",
                    session=debug.stream(session_id),
                    call_id=diag_call_id,
                    tool_name=diag_tool_name,
                    argument_type=argument_type,
                    status=status,
                    reason=reason,
                    **extra,
                )

        if not isinstance(session_id, str) or not session_id:
            _log("rejected", "invalid_session")
            return
        if not isinstance(name, str) or not name:
            _log("rejected", "invalid_tool_name")
            return
        name = base_tool_name(name, self.tool_prefix) if self.tool_prefix else name
        diag_tool_name = debug.identifier(name, private) if debug else "-"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(
                    arguments, parse_constant=_reject_json_constant
                )
            except (TypeError, ValueError, RecursionError):
                _log("rejected", "invalid_arguments")
                return
        if not isinstance(arguments, Mapping):
            _log("rejected", "invalid_arguments")
            return
        record = {
            "id": call_id,
            "name": name,
            "arguments": dict(arguments),
        }
        content_key = tool_call_content_key(record)
        if not content_key:
            _log("rejected", "invalid_call_key")
            return
        key = tool_call_key(record)
        cutoff = time.monotonic() - TOOL_PENDING_TTL
        self._prune_pending(cutoff)
        queue = self._pending.setdefault(session_id, deque(maxlen=TOOL_PENDING_MAX))
        if any(item.get("key") == key for item in queue):
            _log("rejected", "duplicate")
            return
        record["key"] = key
        record["content_key"] = content_key
        record["ts"] = time.monotonic()
        queue.append(record)
        _log("accepted", "stored")

    def _prune_pending(self, cutoff: float) -> None:
        """Drop whole queues whose newest call is older than ``cutoff``."""
        stale = [
            session_id
            for session_id, queue in self._pending.items()
            if not queue or queue[-1].get("ts", 0.0) < cutoff
        ]
        for session_id in stale:
            self._pending.pop(session_id, None)

    def pending_tool_calls(self, session_id: str) -> list[dict]:
        if not isinstance(session_id, str) or not session_id:
            return []
        cutoff = time.monotonic() - TOOL_PENDING_TTL
        self._prune_pending(cutoff)
        queue = self._pending.get(session_id)
        if not queue:
            return []
        return [item for item in queue if item.get("ts", 0.0) >= cutoff]

    def forget_tool_call(self, session_id: str, key: str) -> None:
        queue = self._pending.get(session_id)
        if not queue:
            return
        remaining = deque(
            (item for item in queue if item.get("key") != key),
            maxlen=TOOL_PENDING_MAX,
        )
        if remaining:
            self._pending[session_id] = remaining
        else:
            self._pending.pop(session_id, None)

    def clear_pending(self) -> None:
        self._pending.clear()

    def claim_tool_call(
        self, session_id: str, tool_name: str, tool_call_id: str = ""
    ) -> Optional[dict]:
        """Claim one captured pre-execution call for a UI handler."""
        queue = self._pending.get(session_id)
        if not queue:
            return None
        for record in queue:
            if record.get("name") != tool_name:
                continue
            if tool_call_id and record.get("id") != tool_call_id:
                continue
            queue.remove(record)
            if not queue:
                self._pending.pop(session_id, None)
            return record
        return None

    # -- frame collection --------------------------------------------------

    def collect_frames(
        self,
        chat_id: str,
        delta: str,
        *,
        pending_records: Iterable[Mapping] = (),
        history_records: Iterable[Mapping] = (),
        pending_session_id: str = "",
    ) -> list[dict]:
        """Structured frames for the progress lines in ``delta``.

        The rendered line is only a selector: the payload always comes from the
        recorded arguments. No line, no match, or an ambiguous match yields no
        frame and leaves the text stream untouched.
        """
        lines = progress_lines(delta)
        debug = self.debug
        stream = debug.stream(chat_id) if debug else "-"
        if not lines:
            if debug is not None:
                debug.log(
                    "candidate_select",
                    stream=stream,
                    pending=0,
                    history=0,
                    records=0,
                    candidates=0,
                    matches=0,
                    reason="no_lines",
                )
            return []
        pending_records = tuple(pending_records)
        history_records = tuple(history_records)
        pending_count = len(pending_records)
        history_count = len(history_records)
        candidates: list[tuple[dict, str, list[str]]] = []
        seen_keys: set[str] = set()
        seen_content: set[str] = set()
        for source in (*pending_records, *history_records):
            record = dict(source)
            if record.get("name") in ("prompt_user", "render_spec"):
                continue
            key = tool_call_key(record)
            content_key = record.get("content_key") or tool_call_content_key(record)
            if not key or key in seen_keys or content_key in seen_content:
                continue
            seen_keys.add(key)
            if content_key:
                seen_content.add(content_key)
            candidates.append(
                (record, key, argument_strings(record.get("arguments")))
            )
        if not candidates:
            if debug is not None:
                debug.log(
                    "candidate_select",
                    stream=stream,
                    pending=pending_count,
                    history=history_count,
                    records=0,
                    candidates=0,
                    matches=0,
                    reason="no_records",
                )
            return []
        frames: list[dict] = []
        diagnostic_private = (pending_session_id, chat_id)
        for line in lines:
            matches = [
                (record, key)
                for record, key, strings in candidates
                if not self.is_announced(chat_id, key)
                and line_matches_record(line, record, strings)
            ]
            announced_matches = [
                (record, key)
                for record, key, strings in candidates
                if self.is_announced(chat_id, key)
                and line_matches_record(line, record, strings)
            ]
            if not matches:
                reason = "already_announced" if announced_matches else "no_match"
            elif len(matches) > 1:
                reason = "ambiguous"
            else:
                reason = "matched"
            if debug is not None:
                debug.log(
                    "candidate_select",
                    stream=stream,
                    pending=pending_count,
                    history=history_count,
                    records=len(candidates),
                    candidates=len(matches),
                    matches=len(matches),
                    reason=reason,
                )
                matched_keys = {key for _record, key in matches}
                for record, key, _strings in candidates[:TOOL_FRAME_DEBUG_CANDIDATES_MAX]:
                    debug.log(
                        "candidate",
                        stream=stream,
                        call_id=debug.identifier(
                            record.get("id", ""), diagnostic_private
                        ),
                        tool_name=debug.identifier(
                            record.get("name", ""), diagnostic_private
                        ),
                        matched=key in matched_keys,
                    )
            if len(matches) != 1:
                continue
            record, key = matches[0]
            if not self.mark_announced(chat_id, key):
                continue
            self.forget_tool_call(pending_session_id, key)
            prepared = self.binder(record["arguments"], record["name"])
            if prepared is None:
                if debug is not None:
                    debug.log(
                        "frame_prepare",
                        stream=stream,
                        call_id=debug.identifier(
                            record.get("id", ""), diagnostic_private
                        ),
                        tool_name=debug.identifier(
                            record.get("name", ""), diagnostic_private
                        ),
                        status="skipped",
                        reason="invalid_arguments",
                    )
                continue
            arguments, modified = prepared
            if debug is not None:
                debug.log(
                    "frame_prepare",
                    stream=stream,
                    call_id=debug.identifier(
                        record.get("id", ""), diagnostic_private
                    ),
                    tool_name=debug.identifier(
                        record.get("name", ""), diagnostic_private
                    ),
                    status="prepared",
                    reason="bounded",
                    truncated=modified,
                )
            frame = {
                "id": str(record.get("id", ""))[:TOOL_FRAME_ID_MAX],
                "name": record["name"],
                "arguments": arguments,
                "truncated": modified,
            }
            if record["name"] == "present":
                frame["mode"] = "present"
            frames.append(frame)
        return frames
