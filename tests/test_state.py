"""Private-state permission repair tests."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from hermes_channel_common.state import PrivateStateError, ensure_private_path


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_repairs_permissive_state_tree(tmp_path):
    root = tmp_path / "state"
    nested = root / "blobsd"
    nested.mkdir(parents=True)
    data = nested / "files.key"
    binary = nested / "blobsd"
    data.write_bytes(b"secret")
    binary.write_bytes(b"#!/bin/sh\n")
    for path in (root, nested):
        path.chmod(0o775)
    data.chmod(0o664)
    binary.chmod(0o755)

    ensure_private_path(root, recursive=True)

    assert mode(root) == 0o700
    assert mode(nested) == 0o700
    assert mode(data) == 0o600
    assert mode(binary) == 0o700


def test_missing_path_is_ignored(tmp_path):
    ensure_private_path(tmp_path / "missing")
    ensure_private_path(tmp_path / "missing", recursive=True)


def test_symlink_is_refused_without_touching_target(tmp_path):
    target = tmp_path / "real.json"
    target.write_text("{}", encoding="utf-8")
    target.chmod(0o664)
    link = tmp_path / "allowlist.json"
    link.symlink_to(target)

    with pytest.raises(PrivateStateError, match="symbolic link"):
        ensure_private_path(link)

    assert mode(target) == 0o664


def test_recursive_symlink_is_refused(tmp_path):
    root = tmp_path / "state"
    root.mkdir(mode=0o700)
    target = tmp_path / "outside"
    target.write_text("x", encoding="utf-8")
    root.joinpath("link").symlink_to(target)

    with pytest.raises(PrivateStateError, match="symbolic link"):
        ensure_private_path(root, recursive=True)


def test_foreign_owned_path_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o664)
    if not hasattr(os, "getuid"):
        pytest.skip("no uid support")
    monkeypatch.setattr(os, "getuid", lambda: os.lstat(path).st_uid + 1)

    with pytest.raises(PrivateStateError, match="not owned"):
        ensure_private_path(path)

    assert mode(path) == 0o664


def test_owner_only_modes_are_preserved(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o400)

    ensure_private_path(path)

    assert mode(path) == 0o400
