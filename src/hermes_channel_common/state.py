"""Owner-only permissions for plugin and sidecar state paths (Hermes-free).

Hermes' plugin installer replaces a plugin checkout and can restore state
directories with permissive modes. Channel plugins call
:func:`ensure_private_path` at startup so their owned state is tightened
automatically instead of asking the operator to run ``chmod``. Ownership and
symlink checks remain fail-closed.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path


class PrivateStateError(PermissionError):
    """A state path could not be made owner-only safely."""


def _check_owner(path: Path, info: os.stat_result) -> None:
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise PrivateStateError(f"{path}: state path is not owned by the current user")


def _chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError as exc:
        raise PrivateStateError(
            f"{path}: cannot make state path private ({type(exc).__name__})"
        ) from None


def _ensure_private(path: Path, *, recursive: bool) -> None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise PrivateStateError(
            f"{path}: cannot inspect state path ({type(exc).__name__})"
        ) from None
    if stat.S_ISLNK(info.st_mode):
        raise PrivateStateError(f"{path}: state path is a symbolic link")
    _check_owner(path, info)
    if stat.S_ISDIR(info.st_mode):
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o077:
            _chmod(path, mode & 0o700)
        if recursive:
            try:
                entries = sorted(os.scandir(path), key=lambda entry: entry.name)
            except OSError as exc:
                raise PrivateStateError(
                    f"{path}: cannot inspect state directory ({type(exc).__name__})"
                ) from None
            for entry in entries:
                _ensure_private(Path(entry.path), recursive=True)
        return
    if stat.S_ISREG(info.st_mode):
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o077:
            _chmod(path, mode & 0o700)
        return
    # Sockets and other runtime entries are not regular state files.


def ensure_private_path(path: Path, *, recursive: bool = False) -> None:
    """Tighten an owned state path to owner-only permissions.

    Group and other permission bits are removed while owner-only (or stricter)
    bits are preserved: directories become ``0700``, regular files ``0600``,
    and executable files ``0700``. Missing paths are ignored. Symlinks and
    paths owned by another user raise :class:`PrivateStateError` without
    changing anything.
    """
    _ensure_private(Path(path), recursive=recursive)
