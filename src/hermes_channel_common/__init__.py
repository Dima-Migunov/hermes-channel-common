"""Shared Hermes-facing core for Hermes Agent channel plugins.

Import-light and Hermes-free: ``gateway.*`` and ``hermes_cli.*`` are imported
only inside functions that guard them, so this package imports and tests in a
plain Python environment.
"""

from __future__ import annotations

from .adapter import (
    ChannelAdapterMixin,
    ChannelCore,
    RegistrationError,
    ResponseRouter,
    build_adapter_class,
    live_agent,
    turn_agent,
    validate_registration,
)
from .hashing import sha256_file
from .metadata import (
    COMMAND_ARGUMENT_MODES,
    METADATA_SCHEMA,
    build_command_catalog,
    build_metadata,
    build_model_catalog_provider,
    fallback_command_catalog,
    normalize_command_name,
    read_field,
    read_metadata_field,
)
from .names import (
    OWNED_TOOL_NAMES,
    UI_TOOL_NAMES,
    base_tool_name,
    registered_tool_name,
)
from .payload import (
    OMITTED_MARKER,
    SECRET_MARKER,
    TOOL_ARG_DEPTH_MAX,
    TOOL_ARG_ITEMS_MAX,
    TOOL_ARG_KEYS_MAX,
    TOOL_ARG_MAX_BYTES,
    TOOL_ARG_STRING_MAX,
    TOOL_ARG_UI_DEPTH_MAX,
    TOOL_ARG_UI_ITEMS_MAX,
    TOOL_ARG_UI_KEYS_MAX,
    TOOL_ARG_UI_MAX_BYTES,
    TOOL_ARG_UI_STRING_MAX,
    TRUNCATED_MARKER,
    UNSUPPORTED_MARKER,
    bound_tool_arguments,
    clip_utf8,
    json_size,
    redact_secret_values,
)
from .results import error, failure, ok
from .state import PrivateStateError, ensure_private_path
from .tool_stream import (
    ToolStream,
    file_selector,
    file_selector_matches,
    line_matches_record,
    progress_lines,
    recent_tool_calls,
    tool_call_key,
    tool_call_record,
)
from .ui_sessions import (
    UISessions,
    clarify_answer,
    clarify_cancelled,
    clarify_prompt_payload,
    resolve_clarify,
    retire_clarify,
    run_clarify,
)

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "COMMAND_ARGUMENT_MODES",
    "ChannelAdapterMixin",
    "ChannelCore",
    "METADATA_SCHEMA",
    "OMITTED_MARKER",
    "OWNED_TOOL_NAMES",
    "PrivateStateError",
    "RegistrationError",
    "ResponseRouter",
    "SECRET_MARKER",
    "TOOL_ARG_DEPTH_MAX",
    "TOOL_ARG_ITEMS_MAX",
    "TOOL_ARG_KEYS_MAX",
    "TOOL_ARG_MAX_BYTES",
    "TOOL_ARG_STRING_MAX",
    "TOOL_ARG_UI_DEPTH_MAX",
    "TOOL_ARG_UI_ITEMS_MAX",
    "TOOL_ARG_UI_KEYS_MAX",
    "TOOL_ARG_UI_MAX_BYTES",
    "TOOL_ARG_UI_STRING_MAX",
    "TRUNCATED_MARKER",
    "UI_TOOL_NAMES",
    "UISessions",
    "UNSUPPORTED_MARKER",
    "ToolStream",
    "base_tool_name",
    "bound_tool_arguments",
    "build_adapter_class",
    "build_command_catalog",
    "build_metadata",
    "build_model_catalog_provider",
    "clarify_answer",
    "clarify_cancelled",
    "clarify_prompt_payload",
    "clip_utf8",
    "ensure_private_path",
    "error",
    "failure",
    "fallback_command_catalog",
    "file_selector",
    "file_selector_matches",
    "json_size",
    "line_matches_record",
    "live_agent",
    "normalize_command_name",
    "ok",
    "progress_lines",
    "read_field",
    "read_metadata_field",
    "recent_tool_calls",
    "redact_secret_values",
    "registered_tool_name",
    "resolve_clarify",
    "retire_clarify",
    "run_clarify",
    "sha256_file",
    "tool_call_key",
    "tool_call_record",
    "turn_agent",
    "validate_registration",
]
