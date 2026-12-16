"""Reusable channel adapter core: contract, delivery, frames, and clarify.

Hermes is never imported at module load. The few lookups that need it sit
inside functions with a working fallback, so this module imports and tests in a
plain Python environment.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import types
from collections.abc import Callable, Mapping
from typing import Any, Optional

from .metadata import (
    build_metadata,
    read_field,
    session_latency_ms,
    utc_timestamp,
)
from .tool_stream import FrameDebug, ToolStream, agent_history, progress_lines
from .ui_sessions import (
    UISessions,
    approval_prompt_payload,
    clarify_prompt_payload,
    gateway_clarify,
    observe_exec_approval_settle,
    run_clarify,
    run_exec_approval,
    spawn_write,
)

RESPONSE_TAIL_MAX_CHARS = 4096
SEGMENT_SEPARATOR = "\n\n"


class RegistrationError(RuntimeError):
    """Registration was refused; the message names the reason."""


def missing_symbols(api: Any, required: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return tuple(name for name in required if not hasattr(api, name))


def validate_registration(
    *,
    api: Any,
    required_symbols: tuple[str, ...] | list[str],
    requirements_ok: bool = True,
    config_ok: bool = True,
) -> None:
    """Refuse registration before the adapter starts, naming the reason."""
    missing = missing_symbols(api, required_symbols)
    if missing:
        raise RegistrationError(
            "Hermes plugin API is missing: " + ", ".join(missing)
        )
    if not requirements_ok:
        raise RegistrationError("platform requirements are not met")
    if not config_ok:
        raise RegistrationError("operator configuration is invalid")


def validate_platform_contract(
    *,
    platform_name: str,
    label: str,
    hint: str,
    tool_prefix: str,
    stream_source: Any,
) -> None:
    missing = [
        name
        for name, value in (
            ("platform_name", platform_name),
            ("label", label),
            ("hint", hint),
            ("tool_prefix", tool_prefix),
        )
        if not isinstance(value, str) or not value
    ]
    if not callable(stream_source):
        missing.append("stream_source")
    if missing:
        raise ValueError(
            "channel platform contract is missing: " + ", ".join(missing)
        )


class ResponseRouter:
    """Converts cumulative Hermes content into append-only deltas."""

    def __init__(self, debug: Optional[FrameDebug] = None, buffer_lines: bool = True) -> None:
        self.debug = debug
        self.buffer_lines = buffer_lines
        self._last: dict[str, str] = {}
        self._tails: dict[str, str] = {}
        self._terminal: set[str] = set()

    def reset(self, chat_id: str) -> None:
        self.release(chat_id)

    def release(self, chat_id: str) -> None:
        self._last.pop(chat_id, None)
        self._tails.pop(chat_id, None)
        self._terminal.discard(chat_id)

    def clear(self) -> None:
        self._last.clear()
        self._tails.clear()
        self._terminal.clear()

    def is_terminal(self, chat_id: str) -> bool:
        return chat_id in self._terminal

    def _drain_tail(self, chat_id: str, text: str, *, final: bool) -> str:
        if final or len(text) > RESPONSE_TAIL_MAX_CHARS:
            self._tails.pop(chat_id, None)
            delta = text
            reason = "final" if final else "tail_bound"
        else:
            newline = text.rfind("\n")
            if newline < 0:
                self._tails[chat_id] = text
                delta = ""
                reason = "incomplete_line"
            else:
                self._tails[chat_id] = text[newline + 1 :]
                delta = text[: newline + 1]
                reason = "newline"
        if self.debug is not None:
            self.debug.log(
                "router_buffer",
                stream=self.debug.stream(chat_id),
                status="flushed" if delta else "buffered",
                reason=reason,
                final=final,
                input_length=len(text),
                delta_length=len(delta),
                tail_length=len(self._tails.get(chat_id, "")),
            )
        return delta

    def flush(self, chat_id: str) -> str:
        return self.consume(chat_id, "", final=True)

    def consume(self, chat_id: str, content: str, *, final: bool = False) -> str:
        if chat_id in self._terminal:
            if self.debug is not None:
                self.debug.log(
                    "router_buffer",
                    stream=self.debug.stream(chat_id),
                    status="skipped",
                    reason="terminal",
                    final=final,
                    input_length=len(content),
                    delta_length=0,
                    tail_length=0,
                )
            return ""
        previous = self._last.get(chat_id, "")
        tail = self._tails.get(chat_id, "")
        if content == previous:
            combined = tail
        elif content.startswith(previous):
            combined = tail + content[len(previous) :]
        elif previous.startswith(content):
            if not final:
                if self.debug is not None:
                    self.debug.log(
                        "router_buffer",
                        stream=self.debug.stream(chat_id),
                        status="buffered",
                        reason="shorter_snapshot",
                        final=final,
                        input_length=len(content),
                        delta_length=0,
                        tail_length=len(tail),
                    )
                return ""
            self._tails.pop(chat_id, None)
            if self.debug is not None:
                self.debug.log(
                    "router_buffer",
                    stream=self.debug.stream(chat_id),
                    status="flushed",
                    reason="final_shorter_snapshot",
                    final=final,
                    input_length=len(content),
                    delta_length=len(tail),
                    tail_length=0,
                )
            return tail
        else:
            prefix = tail + SEGMENT_SEPARATOR if previous else tail
            self._last[chat_id] = content
            if not self.buffer_lines:
                delta = prefix + content
                if self.debug is not None:
                    self.debug.log(
                        "router_buffer",
                        stream=self.debug.stream(chat_id),
                        status="flushed" if delta else "buffered",
                        reason="replaced",
                        final=final,
                        input_length=len(content),
                        delta_length=len(delta),
                        tail_length=0,
                    )
                return delta
            return self._drain_tail(chat_id, prefix + content, final=final)
        self._last[chat_id] = content
        if not self.buffer_lines:
            delta = combined
            if self.debug is not None:
                self.debug.log(
                    "router_buffer",
                    stream=self.debug.stream(chat_id),
                    status="flushed" if delta else "buffered",
                    reason="append",
                    final=final,
                    input_length=len(content),
                    delta_length=len(delta),
                    tail_length=0,
                )
            return delta
        return self._drain_tail(chat_id, combined, final=final)

    def mark_terminal(self, chat_id: str) -> bool:
        if chat_id in self._terminal:
            return False
        self._terminal.add(chat_id)
        return True


class ChannelCore:
    """Platform contract plus per-instance routers, tool state, and UI state."""

    def __init__(
        self,
        *,
        platform_name: str,
        label: str,
        hint: str,
        tool_prefix: str,
        stream_source: Callable[[Any, Any], Any],
        clarify_skip: str,
        clarify_cancel: str,
        clarify_gateway: Optional[Callable[[], Any]] = None,
        approval_gateway: Optional[Callable[[], Any]] = None,
        debug: Optional[FrameDebug] = None,
        binder: Optional[Callable[[Any, str], Any]] = None,
        router_buffer_lines: bool = True,
    ) -> None:
        validate_platform_contract(
            platform_name=platform_name,
            label=label,
            hint=hint,
            tool_prefix=tool_prefix,
            stream_source=stream_source,
        )
        self.platform_name = platform_name
        self.label = label
        self.hint = hint
        self.stream_source = stream_source
        self.clarify_skip = clarify_skip
        self.clarify_cancel = clarify_cancel
        self.clarify_gateway = clarify_gateway or gateway_clarify
        self.approval_gateway = approval_gateway
        self.router = ResponseRouter(debug=debug, buffer_lines=router_buffer_lines)
        self.tools = ToolStream(tool_prefix, debug=debug, binder=binder)
        self.ui = UISessions(self.tools)

    # -- session sources ---------------------------------------------------

    def session_source(self, adapter: Any, session: Any) -> Any:
        try:
            return self.stream_source(adapter, session)
        except Exception:
            return None

    def remember_tool_call(self, *args: Any, **kwargs: Any) -> None:
        self.tools.remember_tool_call(*args, **kwargs)

    def release_turn_state(self, chat_id: str) -> None:
        """Forget turn-scoped captures and announcements for one chat."""
        session = self.ui.state.sessions.get(chat_id)
        aliases = [
            key
            for key, candidate in self.ui.state.sessions.items()
            if candidate is session and key != chat_id
        ]
        for key in aliases:
            self.tools.release(chat_id, key)
        self.tools.release_tracking(chat_id)

    # -- delivery ----------------------------------------------------------

    async def deliver(
        self,
        session: Any,
        content: str,
        *,
        finalize: bool,
        metadata_factory: Optional[Callable[[Any], Any]] = None,
        tool_frames_factory: Optional[Callable[[Any, str], Any]] = None,
    ) -> None:
        if session.terminal:
            debug = self.tools.debug
            if debug is not None:
                debug.log(
                    "final_delivery",
                    stream=debug.stream(session.chat_id),
                    status="skipped",
                    reason="terminal",
                    delta_length=0,
                    frames=0,
                )
            return
        delta = self.router.consume(session.chat_id, content, final=finalize)
        frames: Any = None
        emitted_frames = 0
        collection_failed = False
        if delta and tool_frames_factory is not None:
            try:
                frames = tool_frames_factory(session, delta)
                if inspect.isawaitable(frames):
                    frames = await frames
            except Exception:
                frames = None
                collection_failed = True
        for frame in frames or ():
            if not isinstance(frame, Mapping):
                continue
            name = frame.get("name")
            arguments = frame.get("arguments")
            if not isinstance(name, str) or not isinstance(arguments, Mapping):
                continue
            await session.emit_tool(
                frame.get("id") if isinstance(frame.get("id"), str) else "",
                name,
                dict(arguments),
                truncated=bool(frame.get("truncated")),
                mode=frame.get("mode") if isinstance(frame.get("mode"), str) else None,
                title=frame.get("title") if isinstance(frame.get("title"), str) else None,
                display=frame.get("display") if isinstance(frame.get("display"), str) else None,
                request_id=(
                    frame.get("request_id")
                    if isinstance(frame.get("request_id"), str)
                    else None
                ),
            )
            emitted_frames += 1
        if delta:
            await session.append(delta)
        if finalize:
            debug = self.tools.debug
            if debug is not None:
                debug.log(
                    "final_delivery",
                    stream=debug.stream(session.chat_id),
                    status="failed" if collection_failed else "collected",
                    reason=(
                        "collection_failed"
                        if collection_failed
                        else "new_text"
                        if delta
                        else "no_new_text"
                    ),
                    delta_length=len(delta),
                    frames=emitted_frames,
                )
        if finalize and self.router.mark_terminal(session.chat_id):
            metadata: Optional[dict] = None
            if metadata_factory is not None:
                try:
                    metadata = await metadata_factory(session)
                except Exception:
                    metadata = None
            await session.finish(metadata=metadata)
            self.router.release(session.chat_id)
            self.release_turn_state(session.chat_id)

    # -- frames ------------------------------------------------------------

    def tool_frames(self, adapter: Any, session: Any, delta: str) -> list[dict]:
        """Best-effort structured tool calls for the progress lines in ``delta``."""
        lines = progress_lines(delta)
        if not lines:
            return self.tools.collect_frames(session.chat_id, delta)
        if adapter is None:
            debug = self.tools.debug
            if debug is not None:
                debug.log(
                    "candidate_select",
                    stream=debug.stream(session.chat_id),
                    pending=0,
                    history=0,
                    records=0,
                    candidates=0,
                    matches=0,
                    reason="no_adapter",
                )
            return []
        agent = live_agent(adapter, self.session_source(adapter, session))
        agent_session_id = ""
        if agent is not None:
            value = read_field(agent, "session_id")
            agent_session_id = value if isinstance(value, str) else ""
        pending = self.tools.pending_tool_calls(agent_session_id)
        history = (
            self.tools.history_tool_calls(session.chat_id, agent_history(agent))
            if agent is not None
            else []
        )
        return self.tools.collect_frames(
            session.chat_id,
            delta,
            pending_records=pending,
            history_records=history,
            pending_session_id=agent_session_id,
        )

    # -- metadata ----------------------------------------------------------

    async def response_metadata(self, adapter: Any, session: Any) -> dict:
        source = self.session_source(adapter, session)
        model_settings = await _session_model_settings(adapter, source)
        execution = _execution_payload()
        agent = live_agent(adapter, source)
        return build_metadata(
            generated_at=utc_timestamp(),
            latency_ms=session_latency_ms(session),
            model_settings=model_settings,
            turn_usage=_execution_usage(execution),
            session_stats=read_field(execution, "session_usage"),
            agent=agent,
        )


class ChannelAdapterMixin:
    """Shared adapter behavior; the plugin sets ``core``/``platform``/``send_result``."""

    core: ChannelCore
    platform: Any
    send_result: Any
    supports_async_delivery = False
    max_message_length = 0

    def __init__(self, config: Any) -> None:
        super().__init__(config, self.platform)
        self._server: Optional[Any] = None
        self._clarify_tasks: dict[str, asyncio.Task] = {}
        self._clarify_sessions: dict[str, Any] = {}
        self._approval_tasks: dict[str, asyncio.Task] = {}

    def _session(self, chat_id: str) -> Any:
        if self._server is None:
            return None
        return self._server.session_for(chat_id)

    def _no_active_stream(self) -> Any:
        return self.send_result(
            success=False, error=f"no active {self.core.platform_name} stream"
        )

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Any = None,
        metadata: Any = None,
    ) -> Any:
        del reply_to
        session = self._session(chat_id)
        if session is None:
            return self._no_active_stream()
        meta = metadata if isinstance(metadata, Mapping) else {}
        finalize = bool(meta.get("notify") or meta.get("final"))
        if meta.get("_interim_send"):
            finalize = False
        elif not finalize and not meta.get("expect_edits") and session.slash_prompt:
            finalize = True
        await self.core.deliver(
            session,
            content,
            finalize=finalize,
            metadata_factory=self._response_metadata,
            tool_frames_factory=self._tool_frames,
        )
        return self.send_result(success=True, message_id=session.chat_id)

    async def edit_message(
        self,
        chat_id: str,
        message_id: str,
        content: str,
        *,
        finalize: bool = False,
    ) -> Any:
        del message_id
        session = self._session(chat_id)
        if session is None:
            return self._no_active_stream()
        await self.core.deliver(
            session,
            content,
            finalize=finalize,
            metadata_factory=self._response_metadata,
            tool_frames_factory=self._tool_frames,
        )
        return self.send_result(success=True, message_id=session.chat_id)

    def _tool_frames(self, session: Any, delta: str) -> list[dict]:
        return self.core.tool_frames(self, session, delta)

    async def _response_metadata(self, session: Any) -> dict:
        return await self.core.response_metadata(self, session)

    async def send_typing(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        return None

    async def delete_message(self, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return False

    async def get_chat_info(self, chat_id: str) -> dict:
        session = self._session(chat_id)
        name = chat_id
        if session is not None:
            name = (
                getattr(session, "client_key", None)
                or getattr(session, "node_id", None)
                or chat_id
            )
        return {"name": name, "type": "dm"}

    # -- exec approval -----------------------------------------------------

    async def _send_exec_approval_prompt(self, prompt: Any) -> Any:
        """Render Hermes' exec-approval request as an interactive `prompt_user` card."""
        chat_id = getattr(prompt, "chat_id", "")
        session_key = getattr(prompt, "session_key", "")
        request_id = getattr(prompt, "request_id", None)
        actions = getattr(prompt, "actions", None)
        if not isinstance(session_key, str) or not session_key:
            return self.send_result(success=False, error="missing approval session key")
        if not isinstance(request_id, str) or not request_id:
            return self.send_result(success=False, error="missing approval request id")
        session = self._session(chat_id) if isinstance(chat_id, str) else None
        if session is None:
            return self._no_active_stream()
        choices = {
            action[1]
            for action in (actions or ())
            if isinstance(action, (list, tuple))
            and len(action) >= 2
            and isinstance(action[1], str)
            and action[1]
        }
        if not choices:
            return self.send_result(success=False, error="no approval actions")
        payload = approval_prompt_payload(getattr(prompt, "text", ""), actions)
        ui_pending, failure_json = await self.core.ui.begin_wait(
            "prompt_user",
            payload,
            {"session_id": session.chat_id, "tool_call_id": request_id},
        )
        if ui_pending is None:
            return self.send_result(success=False, error=failure_json)
        source = self.core.session_source(self, session)
        actor_id = read_field(source, "user_id")
        if not isinstance(actor_id, str) or not actor_id:
            actor_id = getattr(session, "node_id", None) or getattr(
                session, "client_key", None
            )
        if not isinstance(actor_id, str) or not actor_id:
            actor_id = None
        task = asyncio.create_task(
            run_exec_approval(
                self.core.ui,
                ui_pending,
                session_key,
                request_id,
                choices,
                actor_id=actor_id,
                gateway=self.core.approval_gateway,
            )
        )
        self._approval_tasks[request_id] = task

        def _done(_task: asyncio.Task) -> None:
            self._approval_tasks.pop(request_id, None)

        task.add_done_callback(_done)
        self._observe_exec_approval_settle(session, session_key, request_id)
        return self.send_result(success=True, message_id=request_id)

    def _observe_exec_approval_settle(
        self, session: Any, session_key: str, request_id: str
    ) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def retire() -> None:
            pending = self.core.ui.cancel_call(session, request_id)
            if pending is None or session.terminal:
                return
            spawn_write(
                self.core.ui.emit(
                    session,
                    "emit_tool_result",
                    pending.request_id,
                    pending.tool_call_id,
                    pending.mode,
                )
            )

        def on_settle(_reason: str) -> None:
            try:
                loop.call_soon_threadsafe(retire)
            except RuntimeError:
                pass

        observe_exec_approval_settle(
            session_key,
            request_id,
            on_settle,
            gateway=self.core.approval_gateway,
        )

    # -- clarify -----------------------------------------------------------

    async def send_clarify(
        self,
        chat_id: str,
        question: str,
        choices: Any,
        clarify_id: str,
        session_key: str,
        metadata: Any = None,
    ) -> Any:
        """Render Hermes' native clarify card as a `prompt_user` UI card."""
        del session_key, metadata
        session = self._session(chat_id)
        if session is None:
            return self._no_active_stream()
        multi_select = False
        try:
            pending = self.core.clarify_gateway().get_pending(clarify_id)
            multi_select = bool(getattr(pending, "multi_select", False))
        except Exception:
            pass
        payload = clarify_prompt_payload(
            question,
            choices,
            multi_select,
            skip_value=self.core.clarify_skip,
            cancel_value=self.core.clarify_cancel,
        )
        ui_pending, failure_json = await self.core.ui.begin_wait(
            "prompt_user",
            payload,
            {"session_id": session.chat_id, "tool_call_id": clarify_id},
        )
        if ui_pending is None:
            return self.send_result(success=False, error=failure_json)
        task = asyncio.create_task(self._clarify_await(ui_pending, clarify_id, multi_select))
        self._clarify_tasks[clarify_id] = task
        self._clarify_sessions[clarify_id] = session

        def _done(_task: asyncio.Task) -> None:
            self._clarify_tasks.pop(clarify_id, None)
            self._clarify_sessions.pop(clarify_id, None)

        task.add_done_callback(_done)
        return self.send_result(success=True, message_id=clarify_id)

    async def retire_clarify_card(self, clarify_id: str, notice: Any = None) -> None:
        """Retire a pending clarify card when the gateway stops waiting."""
        del notice
        session = self._clarify_sessions.get(clarify_id)
        if session is None:
            return
        pending = self.core.ui.cancel_call(session, clarify_id)
        if pending is not None and not session.terminal:
            await self.core.ui.emit(
                session,
                "emit_tool_result",
                pending.request_id,
                clarify_id,
                "prompt_user",
            )

    async def _clarify_await(
        self, ui_pending: Any, clarify_id: str, multi_select: bool
    ) -> None:
        await run_clarify(
            self.core.ui,
            ui_pending,
            clarify_id,
            multi_select,
            skip_value=self.core.clarify_skip,
            cancel_value=self.core.clarify_cancel,
            gateway=self.core.clarify_gateway,
        )


def build_adapter_class(
    core: ChannelCore,
    base: Any,
    platform: Any,
    send_result: Any,
) -> Any:
    """Compose the shared mixin with Hermes' runtime-only base class."""

    class ChannelAdapter(ChannelAdapterMixin, base):
        pass

    ChannelAdapter.core = core
    ChannelAdapter.platform = platform
    ChannelAdapter.send_result = send_result
    return ChannelAdapter


# -- guarded Hermes lookups -------------------------------------------------


def _gateway_clarify() -> Any:
    from approval import clarify_gateway

    return clarify_gateway


def _execution_holder_value(holder: Any) -> Any:
    if holder is None:
        return None
    if isinstance(holder, contextvars.ContextVar):
        try:
            return holder.get()
        except Exception:
            return None
    getter = getattr(holder, "get", None)
    if callable(getter) and not isinstance(holder, Mapping):
        try:
            return getter()
        except Exception:
            return None
    if callable(holder) and not isinstance(holder, type):
        try:
            return holder()
        except Exception:
            return None
    return holder


def _execution_payload() -> Any:
    try:
        from gateway import session_results
    except Exception:
        return None
    holder = getattr(session_results, "execution_result", None)
    return _execution_holder_value(holder)


def _execution_usage(value: Any) -> Any:
    return read_field(value, "usage", "turn_usage")


def turn_agent(state: Any) -> Any:
    turn = read_field(state, "turn")
    agent = read_field(turn, "agent")
    if agent is not None:
        return agent
    for name in ("turn_agent", "agent", "cached_agent", "active_agent"):
        agent = read_field(state, name)
        if agent is not None:
            return agent
    return None


def _usable_agent(agent: Any) -> bool:
    if agent is None:
        return False
    try:
        from gateway.run import _AGENT_PENDING_SENTINEL
    except Exception:
        return True
    return agent is not _AGENT_PENDING_SENTINEL


def _lookup(lookup: Any, key: Any) -> Any:
    if not callable(lookup):
        return None
    try:
        return lookup(key)
    except Exception:
        return None


def live_agent(adapter: Any, source: Any) -> Any:
    runner = getattr(adapter, "gateway_runner", None)
    if runner is None or source is None:
        return None
    key_for_source = getattr(runner, "_session_key_for_source", None)
    if not callable(key_for_source):
        return None
    try:
        key = key_for_source(source)
    except Exception:
        return None
    resident = _lookup(getattr(runner, "_resident_agent_for", None), key)
    if _usable_agent(resident):
        return resident
    state = _lookup(getattr(runner, "_peek_session_state", None), key)
    agent = turn_agent(state)
    if _usable_agent(agent):
        return agent
    cached = _lookup(getattr(runner, "_cached_agent_for", None), key)
    if _usable_agent(cached):
        return cached
    return None


async def _session_model_settings(adapter: Any, source: Any) -> Any:
    accessor = getattr(adapter, "get_session_model_settings", None)
    if not callable(accessor):
        return None
    try:
        settings = accessor(source)
        if inspect.isawaitable(settings):
            settings = await settings
    except Exception:
        return None
    return settings
