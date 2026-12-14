"""Channel tool names and their platform prefix (Hermes-free).

Hermes keeps plugin tools in one global namespace, so every model-facing tool
name carries the plugin's prefix; the wire protocol keeps the unprefixed names.
The prefix is plugin-supplied — the library never hardcodes a platform.
"""

from __future__ import annotations

UI_TOOL_NAMES = ("present", "prompt_user", "render_spec")
OWNED_TOOL_NAMES = frozenset((*UI_TOOL_NAMES, "serve_files"))


def registered_tool_name(name: str, prefix: str) -> str:
    """Model-facing name; the wire contract keeps the unprefixed name."""
    return f"{prefix}{name}" if name in OWNED_TOOL_NAMES else name


def base_tool_name(name: str, prefix: str) -> str:
    """Map a prefixed registration name back to the wire/tool mode name."""
    if isinstance(name, str) and name.startswith(prefix):
        candidate = name[len(prefix):]
        if candidate in OWNED_TOOL_NAMES:
            return candidate
    return name
