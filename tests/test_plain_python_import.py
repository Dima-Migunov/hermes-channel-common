"""The package imports with no Hermes installation present."""

from __future__ import annotations

import importlib
import sys

import pytest

PUBLIC_MODULES = (
    "hermes_channel_common",
    "hermes_channel_common.adapter",
    "hermes_channel_common.hashing",
    "hermes_channel_common.managed_files",
    "hermes_channel_common.metadata",
    "hermes_channel_common.names",
    "hermes_channel_common.payload",
    "hermes_channel_common.preview",
    "hermes_channel_common.results",
    "hermes_channel_common.state",
    "hermes_channel_common.tool_stream",
    "hermes_channel_common.ui_sessions",
)


class _BlockHermes:
    """Make any Hermes import fail, including a deferred one."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"gateway", "hermes_cli"}:
            raise ImportError(f"{name} is not available in this environment")
        return None


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_public_module_imports_without_hermes(module_name: str) -> None:
    for name in list(sys.modules):
        if name.split(".")[0] == "hermes_channel_common":
            del sys.modules[name]
    blocker = _BlockHermes()
    sys.meta_path.insert(0, blocker)
    try:
        module = importlib.import_module(module_name)
    finally:
        sys.meta_path.remove(blocker)
    assert module is not None
