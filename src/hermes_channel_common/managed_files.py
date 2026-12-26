"""Managed-files policy and filesystem operations shared by channel plugins.

Hermes-free: no ``gateway.*`` or ``hermes_cli.*`` module is imported. The
sensitive-path rules are a documented snapshot of the Hermes Agent dashboard
credential guard, kept explicit here so both channel plugins share one policy.

Limits: 100 MiB per file, 1000 entries / 256 KiB compact JSON per listing, and
4096 UTF-8 bytes per caller path.
"""

from __future__ import annotations

import errno
import json
import mimetypes
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Optional, Union

MAX_MANAGED_FILE_BYTES = 100 * 1024 * 1024
MAX_LISTING_BYTES = 256 * 1024
MAX_LISTING_ENTRIES = 1000
MAX_PATH_BYTES = 4096
HOSTED_HERMES_HOME = "/opt/data"

_MANAGED_FILES_ROOT_ENV = "HERMES_DASHBOARD_FILES_ROOT"
_LOCKED_ROOT_LABEL = "Files"
_TRUNCATED_KEY_JSON_BYTES = len(',"truncated":true')

ERROR_CODES = frozenset(
    {
        "invalid_path",
        "path_forbidden",
        "not_found",
        "not_a_file",
        "not_a_directory",
        "conflict",
        "directory_not_empty",
        "file_too_large",
        "io_error",
    }
)

# Snapshot of Hermes Agent's managed-files credential basename denylist.
# Case-insensitive on every platform so `.ENV` / `Auth.JSON` cannot slip past
# on a case-insensitive mount.
_SENSITIVE_BASENAMES = frozenset(
    {
        ".envrc",
        "auth.json",
        "auth.lock",
        "auth.json.corrupt",
        "credentials",
        "config.yaml",
        "webhook_subscriptions.json",
        ".anthropic_oauth.json",
        "google_token.json",
        "google_client_secret.json",
        "google_oauth_pending.json",
        "google_oauth.json",
        "vault.key",
        "vault.json.enc",
        ".netrc",
        "_netrc",
        ".pgpass",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
    }
)

# Home-relative credential directories, matched as consecutive path components.
_HOME_CREDENTIAL_DIRS = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    ".azure",
    ".config/gh",
    ".config/gcloud",
)
_SENSITIVE_DIR_SEQUENCES = tuple(
    tuple(part.casefold() for part in directory.split("/"))
    for directory in _HOME_CREDENTIAL_DIRS
)
_HOME_CREDENTIAL_FILES = (
    ".netrc",
    "_netrc",
    ".pgpass",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
)


class ManagedFilesError(Exception):
    """A managed-files failure carrying a stable machine-readable ``code``."""

    CODES = ERROR_CODES

    def __init__(self, code: str, message: Optional[str] = None) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown managed-files error code: {code!r}")
        self.code = code
        self.message = message if message is not None else code
        super().__init__(self.message)


@dataclass(frozen=True)
class ManagedFilesRoot:
    """One allowed managed-files root in switcher order."""

    label: str
    path: str

    def as_dict(self) -> dict[str, str]:
        return {"label": self.label, "path": self.path}


@dataclass(frozen=True)
class ManagedFilesPolicy:
    """Resolved roots, default path, and credential snapshots for one service."""

    roots: tuple[ManagedFilesRoot, ...]
    default_path: str
    can_change_path: bool
    _sensitive_files: frozenset[str] = field(
        default_factory=frozenset, repr=False, compare=False
    )
    _sensitive_dirs: tuple[str, ...] = field(default=(), repr=False, compare=False)

    @classmethod
    def from_environment(
        cls,
        served_root: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        env: Optional[Mapping[str, str]] = None,
    ) -> "ManagedFilesPolicy":
        """Resolve the root policy from the environment; raise when no root is usable."""
        environment: Mapping[str, str] = os.environ if env is None else env
        dashboard = _env_text(environment, _MANAGED_FILES_ROOT_ENV)
        if dashboard:
            locked = _prepare_locked_root(dashboard)
            files, dirs = _credential_stores(_store_home(environment, env is None))
            return cls(
                (ManagedFilesRoot(_LOCKED_ROOT_LABEL, str(locked)),),
                str(locked),
                False,
                files,
                dirs,
            )

        hermes_home = _env_text(environment, "HERMES_HOME")
        if hermes_home and _is_hosted_hermes_home(hermes_home):
            locked = _hosted_locked_root()
            files, dirs = _credential_stores(_store_home(environment, env is None))
            return cls(
                (ManagedFilesRoot(_LOCKED_ROOT_LABEL, str(locked)),),
                str(locked),
                False,
                files,
                dirs,
            )

        raw_home = _env_text(environment, "HOME")
        if not raw_home and env is None:
            try:
                raw_home = str(Path.home())
            except (OSError, RuntimeError):
                raw_home = ""
        home = _readable_directory(raw_home)
        if home is None:
            raise ManagedFilesError("not_found", "home directory is unavailable")
        roots = [ManagedFilesRoot("Home", str(home))]
        served = _readable_directory(served_root)
        if served is not None and served != home:
            roots.append(ManagedFilesRoot("Served files", str(served)))
        files, dirs = _credential_stores(home)
        return cls(tuple(roots), str(home), True, files, dirs)


@dataclass(frozen=True)
class _ResolvedPath:
    requested: Path
    entry_path: Path
    target: Path


class _ManagedFileRead(dict):
    """Read metadata mapping plus an open binary ``handle`` attribute/key."""

    def __init__(
        self,
        *,
        path: str,
        name: str,
        size: int,
        mime_type: str,
        handle: BinaryIO,
    ) -> None:
        super().__init__(
            path=path,
            name=name,
            size=size,
            mime_type=mime_type,
            handle=handle,
        )

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def close(self) -> None:
        handle = self.get("handle")
        if handle is not None and not handle.closed:
            handle.close()

    def __enter__(self) -> "_ManagedFileRead":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False


class ManagedUpload:
    """A streamed upload writing into a sibling temporary file."""

    def __init__(
        self,
        path: Path,
        temp_path: Path,
        size: int,
        handle: BinaryIO,
        existing_mode: Optional[int],
    ) -> None:
        self.path = str(path)
        self.size = size
        self._target = path
        self._temp_path: Optional[Path] = temp_path
        self._handle = handle
        self._existing_mode = existing_mode
        self._written = 0
        self._closed = False
        self._committed = False

    @property
    def written(self) -> int:
        return self._written

    def write(self, chunk: bytes) -> int:
        if self._closed:
            raise ManagedFilesError("io_error", "upload session is closed")
        if isinstance(chunk, str) or not isinstance(
            chunk, (bytes, bytearray, memoryview)
        ):
            raise ManagedFilesError("invalid_path", "upload chunks must be bytes-like")
        data = bytes(chunk)
        if not data:
            return 0
        if self._written + len(data) > self.size:
            self.abort()
            raise ManagedFilesError("file_too_large", "upload exceeds declared size")
        try:
            count = self._handle.write(data)
            if count != len(data):
                raise OSError("short write")
        except OSError:
            self.abort()
            raise ManagedFilesError("io_error") from None
        self._written += count
        return count

    def commit(self) -> dict[str, Any]:
        if self._closed:
            raise ManagedFilesError("io_error", "upload session is closed")
        if self._written != self.size:
            self.abort()
            raise ManagedFilesError("io_error", "upload is incomplete")
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except OSError:
            self.abort()
            raise ManagedFilesError("io_error") from None
        try:
            self._handle.close()
        except OSError:
            self.abort()
            raise ManagedFilesError("io_error") from None
        temp_path = self._temp_path
        if temp_path is None:
            self._closed = True
            raise ManagedFilesError("io_error", "upload session is closed")
        try:
            mode = self._existing_mode if self._existing_mode is not None else 0o644
            os.chmod(temp_path, mode)
            os.replace(temp_path, self._target)
        except OSError as exc:
            self._remove_temp()
            self._closed = True
            if isinstance(exc, (IsADirectoryError, NotADirectoryError, FileExistsError)):
                raise ManagedFilesError("conflict") from None
            raise ManagedFilesError("io_error") from None
        self._temp_path = None
        self._closed = True
        self._committed = True
        _fsync_directory(self._target.parent)
        try:
            info = os.stat(self._target)
        except OSError:
            raise ManagedFilesError("io_error") from None
        return _entry_metadata(self._target, info)

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._handle.close()
        except OSError:
            pass
        self._remove_temp()

    def _remove_temp(self) -> None:
        temp_path = self._temp_path
        self._temp_path = None
        if temp_path is None:
            return
        try:
            os.unlink(temp_path)
        except OSError:
            pass


class ManagedFiles:
    """Shared managed-files service for channel plugins."""

    def __init__(self, policy: ManagedFilesPolicy) -> None:
        if not isinstance(policy, ManagedFilesPolicy):
            raise TypeError("policy must be a ManagedFilesPolicy")
        self.policy = policy
        self._root_paths = tuple(Path(root.path) for root in policy.roots)
        self._sensitive_files = policy._sensitive_files
        self._sensitive_dirs = policy._sensitive_dirs

    @classmethod
    def from_environment(
        cls,
        served_root: Optional[Union[str, os.PathLike[str]]] = None,
        *,
        env: Optional[Mapping[str, str]] = None,
    ) -> "ManagedFiles":
        return cls(ManagedFilesPolicy.from_environment(served_root, env=env))

    def list_directory(
        self, path: Optional[Union[str, os.PathLike[str]]] = None
    ) -> dict[str, Any]:
        resolved = self._resolve_path(path).target
        try:
            info = os.stat(resolved)
        except (FileNotFoundError, NotADirectoryError):
            raise ManagedFilesError("not_found") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        if not stat.S_ISDIR(info.st_mode):
            raise ManagedFilesError("not_a_directory")
        try:
            with os.scandir(resolved) as scan:
                names = [entry.name for entry in scan]
        except FileNotFoundError:
            raise ManagedFilesError("not_found") from None
        except NotADirectoryError:
            raise ManagedFilesError("not_a_directory") from None
        except OSError:
            raise ManagedFilesError("io_error") from None

        candidates: list[dict[str, Any]] = []
        try:
            for name in names:
                entry = self._describe_entry(resolved, name)
                if entry is not None:
                    candidates.append(entry)
        except OSError:
            raise ManagedFilesError("io_error") from None
        candidates.sort(
            key=lambda item: (
                0 if item["is_directory"] else 1,
                item["name"].casefold(),
                item["name"],
            )
        )

        response: dict[str, Any] = {
            "path": str(resolved),
            "parent": self._parent_for(resolved),
            "can_change_path": self.policy.can_change_path,
            "roots": [root.as_dict() for root in self.policy.roots],
            "entries": [],
        }
        entries = response["entries"]
        used = _json_size(response)
        truncated = False
        for index, entry in enumerate(candidates):
            if len(entries) >= MAX_LISTING_ENTRIES:
                truncated = True
                break
            entry_bytes = _json_size(entry)
            separator = 1 if entries else 0
            has_more = index < len(candidates) - 1
            reserved = _TRUNCATED_KEY_JSON_BYTES if has_more else 0
            if used + separator + entry_bytes + reserved > MAX_LISTING_BYTES:
                truncated = True
                break
            entries.append(entry)
            used += separator + entry_bytes
            truncated = has_more
        if truncated:
            response["truncated"] = True
        return response

    def open_read(
        self, path: Optional[Union[str, os.PathLike[str]]] = None
    ) -> _ManagedFileRead:
        resolved = self._resolve_path(path).target
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            fd = os.open(str(resolved), flags)
        except (FileNotFoundError, NotADirectoryError):
            raise ManagedFilesError("not_found") from None
        except IsADirectoryError:
            raise ManagedFilesError("not_a_file") from None
        except OSError as exc:
            if exc.errno == errno.EISDIR:
                raise ManagedFilesError("not_a_file") from None
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                raise ManagedFilesError("not_found") from None
            raise ManagedFilesError("io_error") from None
        try:
            info = os.fstat(fd)
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            raise ManagedFilesError("io_error") from None
        if not stat.S_ISREG(info.st_mode):
            try:
                os.close(fd)
            except OSError:
                pass
            raise ManagedFilesError("not_a_file")
        if info.st_size > MAX_MANAGED_FILE_BYTES:
            try:
                os.close(fd)
            except OSError:
                pass
            raise ManagedFilesError("file_too_large")
        try:
            handle = os.fdopen(fd, "rb")
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            raise ManagedFilesError("io_error") from None
        return _ManagedFileRead(
            path=str(resolved),
            name=resolved.name,
            size=info.st_size,
            mime_type=_mime_type(resolved),
            handle=handle,
        )

    def begin_upload(
        self,
        path: Optional[Union[str, os.PathLike[str]]],
        size: int,
    ) -> ManagedUpload:
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ManagedFilesError("invalid_path", "invalid upload size")
        if size > MAX_MANAGED_FILE_BYTES:
            raise ManagedFilesError("file_too_large")
        resolved = self._resolve_path(path).target
        existing_mode: Optional[int] = None
        try:
            info = os.stat(resolved)
        except FileNotFoundError:
            info = None
        except NotADirectoryError:
            raise ManagedFilesError("conflict") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        if info is not None:
            if not stat.S_ISREG(info.st_mode):
                raise ManagedFilesError("conflict")
            existing_mode = stat.S_IMODE(info.st_mode)
        parent = resolved.parent
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except (FileExistsError, NotADirectoryError):
            raise ManagedFilesError("conflict") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        if not parent.is_dir():
            raise ManagedFilesError("conflict")
        try:
            fd, temp_name = tempfile.mkstemp(
                prefix=".hermes-upload-", dir=str(parent)
            )
        except OSError:
            raise ManagedFilesError("io_error") from None
        try:
            handle = os.fdopen(fd, "wb")
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise ManagedFilesError("io_error") from None
        return ManagedUpload(resolved, Path(temp_name), size, handle, existing_mode)

    def create_directory(
        self, path: Optional[Union[str, os.PathLike[str]]] = None
    ) -> dict[str, Any]:
        resolved = self._resolve_path(path).target
        try:
            info = os.stat(resolved)
        except FileNotFoundError:
            info = None
        except NotADirectoryError:
            raise ManagedFilesError("conflict") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        if info is not None:
            if not stat.S_ISDIR(info.st_mode):
                raise ManagedFilesError("conflict")
            return _entry_metadata(resolved, info)
        try:
            os.makedirs(resolved, exist_ok=True)
        except (FileExistsError, NotADirectoryError):
            raise ManagedFilesError("conflict") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        try:
            info = os.stat(resolved)
        except FileNotFoundError:
            raise ManagedFilesError("not_found") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        if not stat.S_ISDIR(info.st_mode):
            raise ManagedFilesError("conflict")
        return _entry_metadata(resolved, info)

    def delete_path(
        self,
        path: Optional[Union[str, os.PathLike[str]]] = None,
        recursive: bool = False,
    ) -> dict[str, Any]:
        resolved_path = self._resolve_path(path)
        target = resolved_path.target
        entry_path = resolved_path.entry_path
        if _is_filesystem_root(target) or _is_filesystem_root(entry_path):
            raise ManagedFilesError("path_forbidden")
        if self._is_allowed_root(target) or self._is_allowed_root(entry_path):
            raise ManagedFilesError("path_forbidden")
        try:
            info = os.lstat(entry_path)
        except (FileNotFoundError, NotADirectoryError):
            raise ManagedFilesError("not_found") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        if stat.S_ISLNK(info.st_mode):
            try:
                os.unlink(entry_path)
            except (FileNotFoundError, NotADirectoryError):
                raise ManagedFilesError("not_found") from None
            except OSError:
                raise ManagedFilesError("io_error") from None
            return {"path": str(entry_path), "deleted": True}
        if stat.S_ISDIR(info.st_mode):
            if self._is_allowed_root_ancestor(target):
                raise ManagedFilesError("path_forbidden")
            if not recursive:
                raise ManagedFilesError("directory_not_empty")
            self._ensure_tree_deletable(target)
            try:
                shutil.rmtree(target)
            except (FileNotFoundError, NotADirectoryError):
                raise ManagedFilesError("not_found") from None
            except OSError:
                raise ManagedFilesError("io_error") from None
            return {"path": str(target), "deleted": True}
        try:
            os.unlink(entry_path)
        except (FileNotFoundError, NotADirectoryError):
            raise ManagedFilesError("not_found") from None
        except OSError:
            raise ManagedFilesError("io_error") from None
        return {"path": str(entry_path), "deleted": True}

    def _resolve_path(
        self, path: Optional[Union[str, os.PathLike[str]]]
    ) -> _ResolvedPath:
        text = self._input_path_text(path)
        try:
            requested = Path(text)
            target = requested.resolve(strict=False)
            if str(requested) == requested.anchor:
                entry_path = target
            else:
                entry_path = requested.parent.resolve(strict=False) / requested.name
        except OSError:
            raise ManagedFilesError("io_error") from None
        except (RuntimeError, ValueError):
            raise ManagedFilesError("invalid_path") from None
        if not self._within_roots(target):
            raise ManagedFilesError("path_forbidden")
        if self._is_sensitive(requested, entry_path, target):
            raise ManagedFilesError("path_forbidden")
        return _ResolvedPath(requested, entry_path, target)

    def _input_path_text(
        self, path: Optional[Union[str, os.PathLike[str]]]
    ) -> str:
        default = self.policy.default_path
        if path is None:
            text = default
        else:
            try:
                raw = os.fspath(path)
            except TypeError:
                raise ManagedFilesError("invalid_path") from None
            if not isinstance(raw, str):
                raise ManagedFilesError("invalid_path")
            text = raw
        if "\x00" in text:
            raise ManagedFilesError("invalid_path")
        if not text.strip():
            text = default
        try:
            encoded = text.encode("utf-8")
        except UnicodeEncodeError:
            raise ManagedFilesError("invalid_path") from None
        if len(encoded) > MAX_PATH_BYTES:
            raise ManagedFilesError("invalid_path")
        if not os.path.isabs(text):
            raise ManagedFilesError("invalid_path")
        if any(part == ".." for part in text.replace("\\", "/").split("/")):
            raise ManagedFilesError("invalid_path")
        return text

    def _within_roots(self, path: Path) -> bool:
        for root in self._root_paths:
            try:
                if path == root or path.is_relative_to(root):
                    return True
            except ValueError:
                continue
        return False

    def _is_allowed_root(self, path: Path) -> bool:
        return any(path == root for root in self._root_paths)

    def _is_allowed_root_ancestor(self, path: Path) -> bool:
        for root in self._root_paths:
            if root == path:
                continue
            try:
                if root.is_relative_to(path):
                    return True
            except ValueError:
                continue
        return False

    def _is_sensitive(self, *paths: Path) -> bool:
        for path in paths:
            if _is_sensitive_filename(path.name) or _has_sensitive_components(path):
                return True
        for path in paths:
            try:
                real = os.path.realpath(str(path))
            except (OSError, ValueError):
                return True
            if real in self._sensitive_files:
                return True
            for directory in self._sensitive_dirs:
                if _text_under(real, directory):
                    return True
        return False

    def _ensure_tree_deletable(self, target: Path) -> None:
        """Refuse a recursive delete before touching any entry in the tree."""
        stack = [target]
        while stack:
            current = stack.pop()
            if self._is_sensitive(current):
                raise ManagedFilesError("path_forbidden")
            try:
                with os.scandir(current) as scan:
                    for entry in scan:
                        entry_path = Path(entry.path)
                        if self._is_sensitive(entry_path):
                            raise ManagedFilesError("path_forbidden")
                        if entry.is_symlink():
                            try:
                                link_target = entry_path.resolve(strict=False)
                            except (OSError, RuntimeError, ValueError):
                                raise ManagedFilesError("path_forbidden") from None
                            if self._is_sensitive(entry_path, link_target):
                                raise ManagedFilesError("path_forbidden")
                            if not self._within_roots(link_target):
                                raise ManagedFilesError("path_forbidden")
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(entry_path)
            except ManagedFilesError:
                raise
            except (FileNotFoundError, NotADirectoryError):
                raise ManagedFilesError("io_error") from None
            except OSError:
                raise ManagedFilesError("io_error") from None

    def _parent_for(self, target: Path) -> Optional[str]:
        if self._is_allowed_root(target):
            return None
        parent = target.parent
        if parent == target:
            return None
        if self._within_roots(parent):
            return str(parent)
        return None

    def _describe_entry(
        self, base: Path, name: str
    ) -> Optional[dict[str, Any]]:
        entry_path = base / name
        if self._is_sensitive(entry_path):
            return None
        try:
            is_link = entry_path.is_symlink()
        except OSError:
            raise
        if is_link:
            try:
                link_target = entry_path.resolve(strict=False)
            except (OSError, RuntimeError, ValueError):
                link_target = None
            if link_target is None:
                return _broken_entry(entry_path, name)
            if self._is_sensitive(entry_path, link_target):
                return None
            if not self._within_roots(link_target):
                return None
            try:
                info = link_target.stat()
            except FileNotFoundError:
                return _broken_entry(entry_path, name)
            except OSError:
                return _broken_entry(entry_path, name)
            is_directory = stat.S_ISDIR(info.st_mode)
            return {
                "name": name,
                "path": str(link_target),
                "is_directory": is_directory,
                "size": None if is_directory else info.st_size,
                "mtime": info.st_mtime,
                "mime_type": None if is_directory else _mime_type(link_target),
            }
        try:
            info = entry_path.lstat()
        except FileNotFoundError:
            return None
        is_directory = stat.S_ISDIR(info.st_mode)
        return {
            "name": name,
            "path": str(entry_path),
            "is_directory": is_directory,
            "size": None if is_directory else info.st_size,
            "mtime": info.st_mtime,
            "mime_type": None if is_directory else _mime_type(entry_path),
        }


def _env_text(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name)
    if not isinstance(value, str):
        return ""
    return value.strip()


def _store_home(environment: Mapping[str, str], env_is_none: bool) -> Optional[Path]:
    raw = _env_text(environment, "HOME")
    if not raw and env_is_none:
        try:
            raw = str(Path.home())
        except (OSError, RuntimeError):
            raw = ""
    if not raw or "\x00" in raw:
        return None
    try:
        return Path(os.path.realpath(os.path.expanduser(raw)))
    except (OSError, RuntimeError, ValueError):
        return None


def _credential_stores(
    home: Optional[Path],
) -> tuple[frozenset[str], tuple[str, ...]]:
    if home is None:
        return frozenset(), ()
    files = frozenset(
        os.path.realpath(os.path.join(str(home), name))
        for name in _HOME_CREDENTIAL_FILES
    )
    dirs = tuple(
        os.path.realpath(os.path.join(str(home), *directory.split("/")))
        for directory in _HOME_CREDENTIAL_DIRS
    )
    return files, dirs


def _readable_directory(raw: Any) -> Optional[Path]:
    if raw is None:
        return None
    try:
        text = os.fspath(raw)
    except TypeError:
        return None
    if not isinstance(text, str):
        return None
    if not text.strip() or "\x00" in text:
        return None
    try:
        path = Path(text).expanduser().resolve(strict=True)
        if not path.is_dir():
            return None
        if not os.access(path, os.R_OK | os.X_OK):
            return None
        with os.scandir(path):
            pass
        return path
    except (OSError, RuntimeError, ValueError):
        return None


def _prepare_locked_root(raw: str) -> Path:
    text = raw.strip()
    if not text or "\x00" in text:
        raise ManagedFilesError("invalid_path")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        raise ManagedFilesError("invalid_path") from None
    if len(encoded) > MAX_PATH_BYTES:
        raise ManagedFilesError("invalid_path")
    try:
        path = Path(text).expanduser()
    except (OSError, RuntimeError, ValueError):
        raise ManagedFilesError("invalid_path") from None
    if not path.is_absolute() or any(part == ".." for part in path.parts):
        raise ManagedFilesError("invalid_path")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        raise ManagedFilesError("conflict") from None
    except OSError:
        raise ManagedFilesError("io_error") from None
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            raise ManagedFilesError("conflict")
        if not os.access(resolved, os.R_OK | os.X_OK):
            raise ManagedFilesError("io_error")
        with os.scandir(resolved):
            pass
        return resolved
    except ManagedFilesError:
        raise
    except (OSError, RuntimeError, ValueError):
        raise ManagedFilesError("io_error") from None


def _hosted_locked_root() -> Path:
    """Resolve the hosted ``/opt/data`` root without creating a host path.

    A hosted deployment provides the directory; when it is merely absent on
    another host the policy still locks to it and operations fail closed with
    ``not_found`` instead of falling back to the user's home. An existing
    non-directory or unreadable directory is an unusable locked root.
    """
    try:
        path = Path(HOSTED_HERMES_HOME).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        raise ManagedFilesError("invalid_path") from None
    try:
        exists = path.exists()
    except OSError:
        raise ManagedFilesError("io_error") from None
    if not exists:
        return path
    try:
        if not path.is_dir():
            raise ManagedFilesError("conflict")
        if not os.access(path, os.R_OK | os.X_OK):
            raise ManagedFilesError("io_error")
        with os.scandir(path):
            pass
        return path
    except ManagedFilesError:
        raise
    except OSError:
        raise ManagedFilesError("io_error") from None


def _is_hosted_hermes_home(raw: str) -> bool:
    if not raw or "\x00" in raw:
        return False
    try:
        candidate = Path(raw).expanduser().resolve(strict=False)
        hosted = Path(HOSTED_HERMES_HOME).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return False
    return candidate == hosted


def _is_sensitive_filename(name: str) -> bool:
    if not name:
        return False
    lowered = name.casefold()
    if lowered == ".env" or lowered.startswith(".env.") or lowered == ".envrc":
        return True
    return lowered in _SENSITIVE_BASENAMES


def _has_sensitive_components(path: Path) -> bool:
    parts = tuple(part.casefold() for part in path.parts)
    for sequence in _SENSITIVE_DIR_SEQUENCES:
        length = len(sequence)
        for index in range(len(parts) - length + 1):
            if parts[index : index + length] == sequence:
                return True
    return False


def _text_under(path: str, base: str) -> bool:
    if path == base:
        return True
    prefix = base if base.endswith(os.sep) else base + os.sep
    return path.startswith(prefix)


def _entry_metadata(path: Path, info: os.stat_result) -> dict[str, Any]:
    is_directory = stat.S_ISDIR(info.st_mode)
    return {
        "name": path.name,
        "path": str(path),
        "is_directory": is_directory,
        "size": None if is_directory else info.st_size,
        "mtime": info.st_mtime,
        "mime_type": None if is_directory else _mime_type(path),
    }


def _broken_entry(entry_path: Path, name: str) -> dict[str, Any]:
    return {
        "name": name,
        "path": str(entry_path),
        "is_directory": False,
        "broken_link": True,
        "size": None,
        "mtime": None,
        "mime_type": None,
    }


def _mime_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _json_size(value: Any) -> int:
    # ASCII-escaped compact JSON is never smaller than the raw UTF-8 encoding,
    # so bounding this size satisfies either frame encoder.
    return len(
        json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    )


def _is_filesystem_root(path: Path) -> bool:
    try:
        return path.parent == path
    except (OSError, ValueError):
        return False


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
