"""Interactive UI exchanges over a channel (Hermes-free until called).

Sessions and calls are tracked per instance. A client response resolves exactly
one waiting call; an unknown response is discarded and nothing is written to a
client that has no outstanding request.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import secrets
import threading
import types
from collections.abc import Collection, Mapping
from typing import Any, Optional

from .payload import TOOL_ARG_UI_MAX_BYTES, bound_tool_arguments
from .results import error, failure
from .tool_stream import ToolStream

UI_RESPONSE_FOR_MODE = {
    "prompt_user": "answer",
    "render_spec": "spec_validation",
}
UI_PENDING_MAX_PER_STREAM = 8
UI_PENDING_TIMEOUT = 300.0
UI_REQUEST_ID_MAX = 128
UI_TOOL_CALL_ID_MAX = 256

CLARIFY_SKIP_VALUE = "__clarify_skip__"
CLARIFY_CANCEL_VALUE = "__clarify_cancel__"

_DEFERRED_WRITES: set[asyncio.Task] = set()


def spawn_write(coro: Any) -> None:
    """Run a fire-and-forget frame write without losing the task reference."""
    task = asyncio.create_task(coro)
    _DEFERRED_WRITES.add(task)
    task.add_done_callback(_DEFERRED_WRITES.discard)


class UiState:
    """One owner for the UI bookkeeping a connection creates.

    Holds the discoverable live sessions and the pending interactive calls
    behind one lock and one release point, so a disconnect cannot leave a key
    behind.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sessions: dict[str, Any] = {}
        self.pending: dict[tuple, Any] = {}

    def clear_sessions(self) -> list[Any]:
        with self.lock:
            sessions = list(
                {id(session): session for session in self.sessions.values()}.values()
            )
            self.sessions.clear()
            return sessions

    def clear_pending(self) -> list[Any]:
        with self.lock:
            pendings = list(self.pending.values())
            self.pending.clear()
            return pendings


class UISessions:
    """UI session bindings, pending-call registry, and the same-turn flows."""

    def __init__(self, tool_stream: ToolStream, *, server: Any = None) -> None:
        self.tool_stream = tool_stream
        self.server = server
        self.state = UiState()

    @property
    def sessions(self) -> dict[str, Any]:
        return self.state.sessions

    @property
    def pending(self) -> dict[tuple, Any]:
        return self.state.pending

    # -- bindings ----------------------------------------------------------

    def bind(self, session: Any, session_id: str = "") -> None:
        """Make the active stream discoverable by its stream and Hermes ids."""
        with self.state.lock:
            self.state.sessions[session.chat_id] = session
            if isinstance(session_id, str) and session_id:
                self.state.sessions[session_id] = session

    def unbind(self, session: Any) -> None:
        with self.state.lock:
            for key, current in list(self.state.sessions.items()):
                if current is session:
                    self.state.sessions.pop(key, None)

    def find(self, session_id: str) -> Optional[Any]:
        if not isinstance(session_id, str) or not session_id:
            return None
        with self.state.lock:
            session = self.state.sessions.get(session_id)
        if session is not None:
            return session
        if self.server is not None:
            session = self.server.session_for(session_id)
            if session is not None:
                return session
        # Hermes versions that do not pass the stream id in tool context leave
        # exactly one live stream; using it is safe and avoids losing the turn.
        with self.state.lock:
            live = {
                id(candidate): candidate
                for candidate in self.state.sessions.values()
                if not candidate.terminal and not candidate.cancelled
            }
        return next(iter(live.values())) if len(live) == 1 else None

    # -- call registry -----------------------------------------------------

    def call_count(self, session: Any) -> int:
        with self.state.lock:
            return sum(
                1 for pending in self.state.pending.values()
                if pending.session is session
            )

    def begin_call(
        self,
        session: Any,
        hermes_session_id: str,
        tool_call_id: str,
        mode: str,
    ) -> Optional[Any]:
        """Register one bounded pending call; None when the stream cap is hit."""
        if mode not in UI_RESPONSE_FOR_MODE:
            return None
        if not isinstance(tool_call_id, str) or not tool_call_id:
            return None
        if self.call_count(session) >= UI_PENDING_MAX_PER_STREAM:
            return None
        pending = types.SimpleNamespace(
            session=session,
            hermes_session_id=hermes_session_id,
            request_id=secrets.token_hex(16),
            tool_call_id=tool_call_id,
            mode=mode,
            response_type=UI_RESPONSE_FOR_MODE[mode],
            future=concurrent.futures.Future(),
        )
        key = (id(session), pending.request_id, tool_call_id)
        with self.state.lock:
            self.state.pending[key] = pending
        return pending

    def resolve_response(self, session: Any, frame: Mapping) -> bool:
        """Resolve exactly one matching pending call; duplicates are ignored."""
        request_id = frame.get("request_id")
        tool_call_id = frame.get("tool_call_id")
        if not isinstance(request_id, str) or not request_id:
            return False
        if not isinstance(tool_call_id, str) or not tool_call_id:
            return False
        key = (id(session), request_id, tool_call_id)
        with self.state.lock:
            pending = self.state.pending.get(key)
            if pending is None or pending.session is not session:
                return False
            if pending.response_type != frame.get("response_type"):
                return False
            if pending.future.done():
                self.state.pending.pop(key, None)
                return False
            self.state.pending.pop(key, None)
        pending.future.set_result(frame.get("payload"))
        if not session.terminal:
            spawn_write(
                session.emit_tool_result(
                    pending.request_id, pending.tool_call_id, pending.mode
                )
            )
        return True

    def finish_call(self, pending: Any, result: Any) -> None:
        key = (id(pending.session), pending.request_id, pending.tool_call_id)
        with self.state.lock:
            self.state.pending.pop(key, None)
        if not pending.future.done():
            pending.future.set_result(result)

    def cancel_call(self, session: Any, tool_call_id: str) -> Optional[Any]:
        """Resolve one pending call by its tool-call id; None when already gone."""
        with self.state.lock:
            key = next(
                (
                    key
                    for key, pending in self.state.pending.items()
                    if pending.session is session
                    and pending.tool_call_id == tool_call_id
                ),
                None,
            )
            pending = self.state.pending.pop(key, None) if key is not None else None
        if pending is not None and not pending.future.done():
            pending.future.set_result(failure("cancelled"))
        return pending

    def cancel_session(self, session: Any) -> None:
        with self.state.lock:
            keys = [
                key for key, pending in self.state.pending.items()
                if pending.session is session
            ]
            pendings = [self.state.pending.pop(key) for key in keys]
        for pending in pendings:
            if not pending.future.done():
                pending.future.set_result(failure("cancelled"))

    def cancel_all(self) -> None:
        for pending in self.state.clear_pending():
            if not pending.future.done():
                pending.future.set_result(failure("cancelled"))

    def release_session(self, session: Any) -> None:
        self.cancel_session(session)
        self.tool_stream.release_tracking(session.chat_id)
        self.unbind(session)

    # -- stream writes -----------------------------------------------------

    async def emit(self, session: Any, method: str, *args: Any, **kwargs: Any) -> Any:
        """Run one stream write on the server loop, never on a worker loop."""
        loop = getattr(self.server, "_loop", None)
        coro = getattr(session, method)(*args, **kwargs)
        if loop is None or loop is asyncio.get_running_loop():
            return await coro
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))

    # -- same-turn flows ---------------------------------------------------

    def _call_context(
        self, mode: str, arguments: dict, context: Mapping
    ) -> Optional[tuple[Any, str, dict]]:
        session_id = context.get("session_id") or ""
        conversation_id = context.get("conversation_id") or ""
        session = self.find(session_id or conversation_id)
        if session is None or session.terminal or session.cancelled:
            return None
        claim_id = session_id or conversation_id
        requested_id = context.get("tool_call_id") or ""
        record = self.tool_stream.claim_tool_call(claim_id, mode, requested_id)
        if record is not None:
            call_id = record.get("id") or requested_id
            arguments = record.get("arguments") or arguments
        else:
            call_id = requested_id
        if not isinstance(call_id, str) or not call_id:
            return None
        if not isinstance(arguments, dict):
            return None
        return session, call_id, arguments

    async def present(self, arguments: dict, context: Mapping) -> str:
        """Announce one display-only UI call once; never waits.

        Returns ``""`` when the frame was written, else the error code so the
        tool can report delivery honestly.
        """
        resolved = self._call_context("present", arguments, context)
        if resolved is None:
            return "no_active_stream"
        session, call_id, arguments = resolved
        key = f"id:{call_id}"
        if not self.tool_stream.mark_announced(session.chat_id, key):
            return "frame_rejected"
        prepared = self.tool_stream.binder(arguments, "present")
        if prepared is None:
            return "frame_rejected"
        bounded, _modified = prepared
        try:
            delivered = await self.emit(
                session, "emit_tool", call_id, "present", bounded, mode="present"
            )
        except Exception:
            delivered = False
        return "" if delivered else "frame_rejected"

    async def begin_wait(
        self, mode: str, arguments: dict, context: Mapping
    ) -> tuple[Optional[Any], str]:
        """Announce one interactive call; return the pending call or an error."""
        resolved = self._call_context(mode, arguments, context)
        if resolved is None:
            return None, error("no_active_stream")
        session, call_id, arguments = resolved
        key = f"id:{call_id}"
        if not self.tool_stream.mark_announced(session.chat_id, key):
            return None, error("duplicate_call")
        prepared = self.tool_stream.binder(arguments, mode)
        if prepared is None:
            return None, error("invalid_arguments")
        bounded, _modified = prepared
        pending = self.begin_call(
            session, context.get("session_id") or session.chat_id, call_id, mode
        )
        if pending is None:
            return None, error("too_many_pending")
        register = getattr(session, "register_ui_call", None)
        if callable(register) and not register(pending.request_id, call_id, mode):
            self.finish_call(pending, None)
            return None, error("frame_rejected")
        try:
            announced = await self.emit(
                session,
                "emit_tool",
                call_id,
                mode,
                bounded,
                mode=mode,
                request_id=pending.request_id,
            )
            waited = announced and await self.emit(
                session, "emit_tool_wait", pending.request_id, call_id, mode
            )
        except Exception:
            announced = waited = False
        if not (announced and waited):
            self.finish_call(pending, None)
            return None, error("frame_rejected")
        return pending, ""

    async def await_wait(self, pending: Any) -> str:
        """Await one announced call's correlated response as a tool result."""
        try:
            payload = await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(pending.future)),
                timeout=UI_PENDING_TIMEOUT,
            )
        except asyncio.TimeoutError:
            self.finish_call(pending, None)
            return error("timeout")
        except asyncio.CancelledError:
            self.finish_call(pending, None)
            raise
        if not isinstance(payload, dict):
            return error("cancelled")
        try:
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return error("invalid_response")
        if len(encoded.encode("utf-8")) > TOOL_ARG_UI_MAX_BYTES:
            return error("response_too_large")
        return encoded

    async def wait(self, mode: str, arguments: dict, context: Mapping) -> str:
        """Announce and await one same-turn UI response as a tool result."""
        pending, failure_json = await self.begin_wait(mode, arguments, context)
        if pending is None:
            return failure_json
        return await self.await_wait(pending)


def approval_prompt_payload(text: str, actions: Any) -> dict:
    """One exec-approval request as an interactive `prompt_user` card."""
    lines = str(text or "").splitlines()
    header = lines[0].strip() if lines and lines[0].strip() else "Approval required"
    body = "\n".join(lines[1:]).lstrip("\n") if len(lines) > 1 else ""
    children: list[dict] = []
    if body:
        children.append({"_type": "Markdown", "value": body})
    buttons: list[dict] = []
    for action in actions or ():
        if not isinstance(action, (list, tuple)) or len(action) < 2:
            continue
        label, choice = action[0], action[1]
        style = action[2] if len(action) > 2 else ""
        if not isinstance(choice, str) or not choice:
            continue
        if not isinstance(label, str) or not label:
            label = choice
        button: dict[str, Any] = {
            "_type": "Button",
            "label": label,
            "_action": {"type": "answer", "value": choice},
        }
        if style in ("primary", "secondary", "outline", "ghost", "danger"):
            button["buttonStyle"] = style
        elif style == "":
            button["buttonStyle"] = "secondary"
        buttons.append(button)
    if buttons:
        children.append({"_type": "Col", "gap": 2, "children": buttons})
    return {"question": header, "components": children}


def approval_choice(payload: Any, choices: Collection[str]) -> Optional[str]:
    """One offered approval choice from a client `prompt_user` answer, or None."""
    if not isinstance(payload, Mapping) or payload.get("ok") is False:
        return None
    value = payload.get("value")
    if not isinstance(value, str) or value not in choices:
        return None
    return value


# -- native exec-approval bridge -------------------------------------------


def gateway_approval() -> Any:
    """The Hermes approval gate module; import stays inside the call, guarded."""
    from approval import gate

    return gate


def resolve_exec_approval(
    session_key: str,
    choice: str,
    request_id: str,
    *,
    actor_id: Optional[str] = None,
    gateway: Any = None,
) -> int:
    try:
        gate = (gateway or gateway_approval)()
        card_resolver = getattr(gate, "resolve_gateway_approval_card", None)
        if callable(card_resolver):
            return int(
                card_resolver(session_key, choice, request_id, actor_id=actor_id)
            )
        legacy = getattr(gate, "resolve_gateway_approval", None)
        if not callable(legacy):
            return 0
        try:
            return int(legacy(session_key, choice, request_id=request_id))
        except TypeError:
            return int(legacy(session_key, choice))
    except Exception:
        return 0


def observe_exec_approval_settle(
    session_key: str,
    request_id: str,
    callback: Any,
    *,
    gateway: Any = None,
) -> bool:
    try:
        gate = (gateway or gateway_approval)()
        observe = getattr(gate, "observe_gateway_settle", None)
        if not callable(observe):
            return False
        return bool(observe(session_key, request_id, callback))
    except Exception:
        return False


async def run_exec_approval(
    ui: UISessions,
    pending: Any,
    session_key: str,
    request_id: str,
    choices: Collection[str],
    *,
    actor_id: Optional[str] = None,
    gateway: Any = None,
) -> None:
    """Resolve the approval behind one card answer; unoffered answers resolve nothing."""
    raw = await ui.await_wait(pending)
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return
    choice = approval_choice(payload, choices)
    if choice is None:
        return
    resolve_exec_approval(
        session_key,
        choice,
        request_id,
        actor_id=actor_id,
        gateway=gateway,
    )


# -- native clarify bridge --------------------------------------------------


def gateway_clarify() -> Any:
    """The Hermes clarify gateway; import stays inside the call, guarded."""
    from approval import clarify_gateway

    return clarify_gateway


def clarify_cancelled(gateway: Any = None) -> str:
    try:
        return (gateway or gateway_clarify)().CANCELLED
    except Exception:
        return "\x00cancelled"


def resolve_clarify(
    clarify_id: str, response: str, gateway: Any = None
) -> bool:
    try:
        return bool(
            (gateway or gateway_clarify)().resolve_gateway_clarify(
                clarify_id, response
            )
        )
    except Exception:
        return False


def clarify_prompt_payload(
    question: str,
    choices: Any,
    multi_select: bool,
    *,
    skip_value: str = CLARIFY_SKIP_VALUE,
    cancel_value: str = CLARIFY_CANCEL_VALUE,
) -> dict:
    """One built-in clarify question as an interactive `prompt_user` form."""
    children: list[dict] = []
    if choices:
        options = [{"label": str(choice), "value": str(choice)} for choice in choices]
        control: dict[str, Any] = {
            "_type": "CheckboxGroup" if multi_select else "RadioGroup",
            "name": "q0",
            "options": options,
            "required": not multi_select,
        }
        if not multi_select:
            control["defaultValue"] = options[0]["value"]
        children.append(control)
        children.append(
            {
                "_type": "Input",
                "name": "q0_other",
                "label": "Other",
                "placeholder": "Type your answer",
                "required": False,
            }
        )
    else:
        children.append({"_type": "Input", "name": "q0", "required": True})
    children.append({"_type": "Button", "label": "Send", "submit": True})
    children.append(
        {
            "_type": "Button",
            "label": "Skip",
            "_action": {"type": "answer", "value": skip_value},
        }
    )
    children.append(
        {
            "_type": "Button",
            "label": "Cancel",
            "_action": {"type": "answer", "value": cancel_value},
        }
    )
    return {
        "question": question,
        "components": [
            {"_type": "Form", "_action": {"type": "answer"}, "children": children}
        ],
    }


def clarify_answer(
    payload: Mapping,
    multi_select: bool,
    *,
    skip_value: str = CLARIFY_SKIP_VALUE,
    cancel_value: str = CLARIFY_CANCEL_VALUE,
    gateway: Any = None,
) -> str:
    """Selected choice, free text, or skip from one `prompt_user` answer."""
    value = payload.get("value")
    if value == skip_value:
        try:
            return (gateway or gateway_clarify)().SKIPPED
        except Exception:
            return "\x00skipped"
    if value == cancel_value:
        return clarify_cancelled(gateway)
    if isinstance(value, dict):
        other = value.get("q0_other")
        if isinstance(other, str) and other.strip():
            return other.strip()
        value = value.get("q0")
    if value is None:
        return ""
    if multi_select:
        selected = value if isinstance(value, list) else [value]
        return json.dumps([str(item) for item in selected], ensure_ascii=False)
    return str(value)


async def run_clarify(
    ui: UISessions,
    pending: Any,
    clarify_id: str,
    multi_select: bool,
    *,
    skip_value: str = CLARIFY_SKIP_VALUE,
    cancel_value: str = CLARIFY_CANCEL_VALUE,
    gateway: Any = None,
) -> None:
    """Resolve one native clarify call from the card answer that arrives."""
    raw = await ui.await_wait(pending)
    try:
        answer_payload = json.loads(raw)
    except (TypeError, ValueError):
        answer_payload = None
    if not isinstance(answer_payload, dict) or answer_payload.get("ok") is False:
        resolve_clarify(clarify_id, clarify_cancelled(gateway), gateway)
        return
    resolve_clarify(
        clarify_id,
        clarify_answer(
            answer_payload,
            multi_select,
            skip_value=skip_value,
            cancel_value=cancel_value,
            gateway=gateway,
        ),
        gateway,
    )


async def retire_clarify(
    ui: UISessions, session: Any, clarify_id: str, mode: str = "prompt_user"
) -> None:
    """Retire a pending clarify card when the gateway stops waiting."""
    pending = ui.cancel_call(session, clarify_id)
    if pending is not None and not session.terminal:
        await ui.emit(
            session, "emit_tool_result", pending.request_id, clarify_id, mode
        )
