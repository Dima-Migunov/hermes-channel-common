"""Managed-files policy, security guards, and filesystem operations."""

from __future__ import annotations

import ast
import json
import os
import stat
from pathlib import Path

import pytest

from hermes_channel_common import (
    MAX_LISTING_BYTES,
    MAX_LISTING_ENTRIES,
    MAX_MANAGED_FILE_BYTES,
    ManagedFiles,
    ManagedFilesError,
    ManagedFilesPolicy,
)
from hermes_channel_common import managed_files as managed_files_module


def _service(
    tmp_path: Path,
    *,
    served: Path | str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[ManagedFiles, Path]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {"HOME": str(home)}
    if extra_env:
        env.update(extra_env)
    return ManagedFiles.from_environment(served_root=served, env=env), home


def _write(path: Path, data: bytes = b"data") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _code(exc_info: pytest.ExceptionInfo[ManagedFilesError]) -> str:
    return exc_info.value.code


# 1. Policy, paths, sensitive guard


def test_default_policy_exposes_home_and_served_files(tmp_path: Path) -> None:
    served = tmp_path / "served"
    served.mkdir()
    service, home = _service(tmp_path, served=served)

    assert [(root.label, root.path) for root in service.policy.roots] == [
        ("Home", str(home)),
        ("Served files", str(served)),
    ]
    assert service.policy.default_path == str(home)
    assert service.policy.can_change_path is True

    listing = service.list_directory()
    assert listing["path"] == str(home)
    assert listing["can_change_path"] is True
    assert listing["roots"] == [
        {"label": "Home", "path": str(home)},
        {"label": "Served files", "path": str(served)},
    ]
    assert listing["parent"] is None


def test_missing_or_unreadable_served_root_is_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    missing = tmp_path / "missing-served"
    service = ManagedFiles.from_environment(
        served_root=missing, env={"HOME": str(home)}
    )
    assert [root.label for root in service.policy.roots] == ["Home"]
    assert service.policy.can_change_path is True

    file_served = _write(tmp_path / "not-a-dir")
    service = ManagedFiles.from_environment(
        served_root=file_served, env={"HOME": str(home)}
    )
    assert [root.label for root in service.policy.roots] == ["Home"]

    if os.geteuid() != 0:
        unreadable = tmp_path / "unreadable"
        unreadable.mkdir()
        unreadable.chmod(0)
        try:
            service = ManagedFiles.from_environment(
                served_root=unreadable, env={"HOME": str(home)}
            )
            assert [root.label for root in service.policy.roots] == ["Home"]
        finally:
            unreadable.chmod(0o755)

    monkeypatch.setattr(managed_files_module, "HOSTED_HERMES_HOME", str(tmp_path / "unused"))
    service = ManagedFiles.from_environment(served_root="", env={"HOME": str(home)})
    assert [root.label for root in service.policy.roots] == ["Home"]


def test_duplicate_served_root_is_collapsed(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    alias = tmp_path / "home-alias"
    alias.symlink_to(home)
    for served in (home, alias):
        service = ManagedFiles.from_environment(
            served_root=served, env={"HOME": str(home)}
        )
        assert [(root.label, root.path) for root in service.policy.roots] == [
            ("Home", str(home.resolve()))
        ]


def test_dashboard_root_locks_to_single_created_root(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    served = tmp_path / "served"
    served.mkdir()
    locked = tmp_path / "locked-root"
    service = ManagedFiles.from_environment(
        served_root=served,
        env={
            "HOME": str(home),
            "HERMES_DASHBOARD_FILES_ROOT": str(locked),
        },
    )
    canonical = str(locked.resolve())
    assert locked.is_dir()
    assert [(root.label, root.path) for root in service.policy.roots] == [
        ("Files", canonical)
    ]
    assert service.policy.default_path == canonical
    assert service.policy.can_change_path is False
    listing = service.list_directory()
    assert listing["path"] == canonical
    assert listing["can_change_path"] is False
    assert listing["roots"] == [{"label": "Files", "path": canonical}]
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory(str(home))
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory(str(served))
    assert _code(exc) == "path_forbidden"


def test_hosted_hermes_home_locks_to_single_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    hosted = tmp_path / "hosted"
    hosted.mkdir()
    monkeypatch.setattr(managed_files_module, "HOSTED_HERMES_HOME", str(hosted))
    service = ManagedFiles.from_environment(
        served_root=home,
        env={"HOME": str(home), "HERMES_HOME": str(hosted)},
    )
    canonical = str(hosted.resolve())
    assert [(root.label, root.path) for root in service.policy.roots] == [
        ("Files", canonical)
    ]
    assert service.policy.can_change_path is False
    listing = service.list_directory()
    assert listing["path"] == canonical
    assert listing["roots"] == [{"label": "Files", "path": canonical}]
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory(str(home))
    assert _code(exc) == "path_forbidden"


def test_hosted_locked_root_missing_or_unusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    missing_hosted = tmp_path / "missing-hosted"
    monkeypatch.setattr(
        managed_files_module, "HOSTED_HERMES_HOME", str(missing_hosted)
    )
    service = ManagedFiles.from_environment(
        env={"HOME": str(home), "HERMES_HOME": str(missing_hosted)}
    )
    assert [(root.label, root.path) for root in service.policy.roots] == [
        ("Files", str(missing_hosted.resolve()))
    ]
    assert service.policy.can_change_path is False
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory()
    assert _code(exc) == "not_found"
    assert not missing_hosted.exists()

    file_hosted = _write(tmp_path / "hosted-file")
    monkeypatch.setattr(managed_files_module, "HOSTED_HERMES_HOME", str(file_hosted))
    with pytest.raises(ManagedFilesError) as exc:
        ManagedFiles.from_environment(
            env={"HOME": str(home), "HERMES_HOME": str(file_hosted)}
        )
    assert _code(exc) == "conflict"


def test_unavailable_home_fails_closed(tmp_path: Path) -> None:
    for home in (tmp_path / "missing", _write(tmp_path / "home-file")):
        with pytest.raises(ManagedFilesError) as exc:
            ManagedFiles.from_environment(env={"HOME": str(home)})
        assert exc.value.code in ManagedFilesError.CODES
    with pytest.raises(ManagedFilesError):
        ManagedFiles.from_environment(env={})


def test_unusable_locked_root_fails_closed(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    file_root = _write(tmp_path / "locked-file")
    with pytest.raises(ManagedFilesError) as exc:
        ManagedFiles.from_environment(
            env={
                "HOME": str(home),
                "HERMES_DASHBOARD_FILES_ROOT": str(file_root),
            }
        )
    assert _code(exc) == "conflict"

    with pytest.raises(ManagedFilesError) as exc:
        ManagedFiles.from_environment(
            env={
                "HOME": str(home),
                "HERMES_DASHBOARD_FILES_ROOT": str(file_root / "nested"),
            }
        )
    assert _code(exc) in {"io_error", "conflict"}


def test_from_environment_reads_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    service = ManagedFiles.from_environment()
    assert [root.path for root in service.policy.roots] == [str(home.resolve())]


def test_path_validation_and_containment(tmp_path: Path) -> None:
    served = tmp_path / "served"
    served.mkdir()
    sub = served / "sub"
    sub.mkdir()
    _write(sub / "file.txt", b"ok")
    service, home = _service(tmp_path, served=served)

    # Blank paths select home.
    assert service.list_directory(None)["path"] == str(home)
    assert service.list_directory("")["path"] == str(home)
    assert service.list_directory("   ")["path"] == str(home)

    # Paths inside the second allowed root work.
    listing = service.list_directory(str(sub))
    assert listing["path"] == str(sub.resolve())
    assert listing["parent"] == str(served.resolve())
    with service.open_read(str(sub / "file.txt")) as read:
        assert read["handle"].read() == b"ok"

    # Lexical validation.
    invalid_paths = [
        str(home / ".." / "escape"),
        str(home / "nested" / ".." / "x"),
        "relative/path",
        str(home / ("a" * 5000)),
        f"{home}/file\x00name",
    ]
    for raw in invalid_paths:
        with pytest.raises(ManagedFilesError) as exc:
            service.list_directory(raw)
        assert _code(exc) == "invalid_path"

    # Containment rejects paths outside every root, even before existence checks.
    outside = tmp_path / "outside"
    outside.mkdir()
    for raw in (str(outside), str(outside / "missing"), "/etc"):
        with pytest.raises(ManagedFilesError) as exc:
            service.list_directory(raw)
        assert _code(exc) == "path_forbidden"


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = _write(outside_dir / "secret.txt", b"secret")
    link_file = home / "escape-file"
    link_file.symlink_to(outside_file)
    link_dir = home / "escape-dir"
    link_dir.symlink_to(outside_dir)
    dangling_outside = tmp_path / "outside-missing"
    link_dangling = home / "escape-dangling"
    link_dangling.symlink_to(dangling_outside)

    with pytest.raises(ManagedFilesError) as exc:
        service.open_read(str(link_file))
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        service.open_read(str(link_dangling))
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(link_dangling))
    assert _code(exc) == "path_forbidden"
    names = {entry["name"] for entry in service.list_directory()["entries"]}
    assert "escape-dir" not in names
    assert "escape-file" not in names
    assert "escape-dangling" not in names
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory(str(link_dir))
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        service.begin_upload(str(link_dir / "new.txt"), 1)
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        service.create_directory(str(link_dir / "new-dir"))
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(link_file))
    assert _code(exc) == "path_forbidden"
    assert outside_file.exists()


def test_sensitive_paths_are_hidden_and_refused(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    _write(home / ".env", b"SECRET=1")
    _write(home / ".env.local", b"SECRET=2")
    _write(home / ".ENV", b"SECRET=3")
    _write(home / ".envrc", b"export SECRET=4")
    _write(home / "auth.json", b"{}")
    _write(home / "Auth.JSON", b"{}")
    _write(home / "auth.lock", b"")
    _write(home / ".netrc", b"machine")
    _write(home / ".ssh" / "id_rsa", b"key")
    _write(home / ".config" / "gh" / "hosts.yml", b"token")
    _write(home / ".aws" / "credentials", b"aws")
    _write(home / ".docker" / "config.json", b"docker")
    _write(home / ".gitignore", b"ignored\n")
    _write(home / ".hidden", b"hidden")

    listing = service.list_directory()
    names = {entry["name"] for entry in listing["entries"]}
    for hidden in (
        ".env",
        ".env.local",
        ".ENV",
        ".envrc",
        "auth.json",
        "Auth.JSON",
        "auth.lock",
        ".netrc",
        ".ssh",
        ".aws",
        ".docker",
    ):
        assert hidden not in names
    assert {".gitignore", ".hidden"} <= names
    config_listing = service.list_directory(str(home / ".config"))
    assert [entry["name"] for entry in config_listing["entries"]] == []

    sensitive_paths = [
        home / ".env",
        home / ".env.local",
        home / ".envrc",
        home / "auth.json",
        home / "auth.lock",
        home / ".netrc",
        home / ".ssh",
        home / ".ssh" / "id_rsa",
        home / ".config" / "gh",
        home / ".config" / "gh" / "hosts.yml",
        home / ".env.production",
    ]
    for path in sensitive_paths:
        with pytest.raises(ManagedFilesError) as exc:
            service.open_read(str(path))
        assert _code(exc) == "path_forbidden"
        with pytest.raises(ManagedFilesError) as exc:
            service.begin_upload(str(path), 1)
        assert _code(exc) == "path_forbidden"
        with pytest.raises(ManagedFilesError) as exc:
            service.create_directory(str(path))
        assert _code(exc) == "path_forbidden"
        with pytest.raises(ManagedFilesError) as exc:
            service.delete_path(str(path), recursive=True)
        assert _code(exc) == "path_forbidden"
    assert (home / ".ssh" / "id_rsa").exists()


def test_symlink_into_credential_store_is_refused(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    service = ManagedFiles.from_environment(env={"HOME": str(home)})
    _write(home / ".env", b"SECRET=1")
    _write(home / "keys" / "id_rsa", b"key")
    (home / ".ssh").symlink_to(home / "keys")
    (home / "alias-env").symlink_to(home / ".env")
    rooted_service = ManagedFiles.from_environment(env={"HOME": str(home)})

    listing = rooted_service.list_directory()
    names = {entry["name"] for entry in listing["entries"]}
    assert ".ssh" not in names
    assert ".env" not in names
    assert "alias-env" not in names
    # The resolved target of ~/.ssh is a credential store even under its real name.
    assert "keys" not in names

    with pytest.raises(ManagedFilesError) as exc:
        rooted_service.open_read(str(home / "keys" / "id_rsa"))
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        rooted_service.open_read(str(home / "alias-env"))
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        rooted_service.delete_path(str(home / "keys" / "id_rsa"))
    assert _code(exc) == "path_forbidden"
    assert service.list_directory()["path"] == str(home.resolve())
    assert (home / "keys" / "id_rsa").exists()


# 2. Listing and reads


def test_listing_metadata_sorting_and_parent(tmp_path: Path) -> None:
    served = tmp_path / "served"
    served.mkdir()
    _write(served / "sub" / "inner.txt")
    service, home = _service(tmp_path, served=served)
    for directory in ("b_dir", "A_dir", "sub"):
        (home / directory).mkdir()
    _write(home / "zeta.txt", b"z")
    _write(home / "Beta.TXT", b"bb")
    _write(home / "image.png", b"\x89PNG\r\n\x1a\n")
    _write(home / "blob.unknownext", b"x")
    _write(home / ".hidden", b"h")
    broken = home / "link_broken"
    broken.symlink_to(home / "missing-target")
    outside = _write(tmp_path / "outside.txt", b"outside")
    (home / "link_outside").symlink_to(outside)
    (home / "link_outside_dangling").symlink_to(tmp_path / "outside-missing")

    listing = service.list_directory(str(home))
    assert listing["path"] == str(home)
    assert listing["parent"] is None
    assert listing["can_change_path"] is True
    assert listing["roots"] == [
        {"label": "Home", "path": str(home)},
        {"label": "Served files", "path": str(served)},
    ]
    assert "truncated" not in listing

    entries = listing["entries"]
    names = [entry["name"] for entry in entries]
    assert names == [
        "A_dir",
        "b_dir",
        "sub",
        ".hidden",
        "Beta.TXT",
        "blob.unknownext",
        "image.png",
        "link_broken",
        "zeta.txt",
    ]
    assert "link_outside" not in names
    assert "link_outside_dangling" not in names
    directories = [entry for entry in entries if entry["is_directory"]]
    assert [entry["name"] for entry in directories] == ["A_dir", "b_dir", "sub"]
    assert all(entry["size"] is None for entry in directories)
    assert all(entry["mime_type"] is None for entry in directories)

    by_name = {entry["name"]: entry for entry in entries}
    zeta = by_name["zeta.txt"]
    assert zeta["path"] == str(home / "zeta.txt")
    assert zeta["size"] == 1
    assert zeta["mime_type"] == "text/plain"
    assert isinstance(zeta["mtime"], float)
    assert "broken_link" not in zeta
    assert by_name["image.png"]["mime_type"] == "image/png"
    assert by_name["blob.unknownext"]["mime_type"] == "application/octet-stream"
    assert by_name[".hidden"]["size"] == 1
    assert by_name["Beta.TXT"]["size"] == 2

    broken_entry = by_name["link_broken"]
    assert broken_entry == {
        "name": "link_broken",
        "path": str(home / "link_broken"),
        "is_directory": False,
        "broken_link": True,
        "size": None,
        "mtime": None,
        "mime_type": None,
    }

    sub_listing = service.list_directory(str(home / "sub"))
    assert sub_listing["path"] == str(home / "sub")
    assert sub_listing["parent"] == str(home)
    served_listing = service.list_directory(str(served))
    assert served_listing["path"] == str(served)
    assert served_listing["parent"] is None
    nested_listing = service.list_directory(str(served / "sub"))
    assert nested_listing["parent"] == str(served)


def test_nested_served_root_parent_navigation(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    nested_served = home / "exports"
    nested_served.mkdir()
    (nested_served / "sub").mkdir()
    service = ManagedFiles.from_environment(
        served_root=nested_served, env={"HOME": str(home)}
    )
    assert service.list_directory(str(nested_served))["parent"] is None
    assert service.list_directory(str(nested_served / "sub"))["parent"] == str(
        nested_served.resolve()
    )
    assert (
        service.list_directory(str(home))["parent"] is None
    )


def test_listing_missing_and_not_directory(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    file_path = _write(home / "file.txt")
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory(str(home / "missing"))
    assert _code(exc) == "not_found"
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory(str(file_path))
    assert _code(exc) == "not_a_directory"


def test_listing_entry_cap(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    for index in range(MAX_LISTING_ENTRIES + 5):
        (home / f"file-{index:04d}.txt").touch()
    listing = service.list_directory()
    assert len(listing["entries"]) == MAX_LISTING_ENTRIES
    assert listing["truncated"] is True
    assert listing["entries"][0]["name"] == "file-0000.txt"
    assert listing["entries"][-1]["name"] == "file-0999.txt"
    assert (
        len(
            json.dumps(
                listing, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        )
        <= MAX_LISTING_BYTES
    )


def test_listing_byte_cap(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    for index in range(700):
        name = f"{index:04d}-" + ("x" * 190) + ".txt"
        (home / name).touch()
    listing = service.list_directory()
    assert listing["truncated"] is True
    assert 0 < len(listing["entries"]) < 700
    encoded = json.dumps(
        listing, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    assert len(encoded) <= MAX_LISTING_BYTES


def test_open_read_metadata_stream_and_errors(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    content = b"hello\nworld"
    source = _write(home / "notes.txt", content)
    _write(home / "data.unknownext", b"abc")
    link = home / "alias.txt"
    link.symlink_to(source)
    directory = home / "adir"
    directory.mkdir()

    with service.open_read(str(source)) as read:
        assert isinstance(read, dict)
        assert read["path"] == str(source)
        assert read["name"] == "notes.txt"
        assert read["size"] == len(content)
        assert read["mime_type"] == "text/plain"
        assert read.path == str(source)
        assert read.name == "notes.txt"
        handle = read["handle"]
        assert handle.read(5) == b"hello"
        assert handle.read() == b"\nworld"
    assert handle.closed

    with service.open_read(str(link)) as read:
        assert read["path"] == str(source)
        assert read["name"] == "notes.txt"
        assert read["handle"].read() == content

    with service.open_read(str(home / "data.unknownext")) as read:
        assert read["mime_type"] == "application/octet-stream"

    with pytest.raises(ManagedFilesError) as exc:
        service.open_read(str(home / "missing.txt"))
    assert _code(exc) == "not_found"
    with pytest.raises(ManagedFilesError) as exc:
        service.open_read(str(directory))
    assert _code(exc) == "not_a_file"

    oversized = home / "oversized.bin"
    with oversized.open("wb") as handle:
        handle.truncate(MAX_MANAGED_FILE_BYTES + 1)
    with pytest.raises(ManagedFilesError) as exc:
        service.open_read(str(oversized))
    assert _code(exc) == "file_too_large"

    exact = home / "exact.bin"
    with exact.open("wb") as handle:
        handle.truncate(MAX_MANAGED_FILE_BYTES)
    with service.open_read(str(exact)) as read:
        assert read["size"] == MAX_MANAGED_FILE_BYTES


# 3. Mutations


def test_create_directory_rules(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    target = home / "a" / "b" / "c"
    entry = service.create_directory(str(target))
    assert target.is_dir()
    assert entry["name"] == "c"
    assert entry["path"] == str(target)
    assert entry["is_directory"] is True
    assert entry["size"] is None
    assert entry["mime_type"] is None
    assert isinstance(entry["mtime"], float)

    existing = service.create_directory(str(target))
    assert existing["path"] == str(target)
    assert existing["is_directory"] is True

    file_target = _write(home / "existing.txt")
    with pytest.raises(ManagedFilesError) as exc:
        service.create_directory(str(file_target))
    assert _code(exc) == "conflict"
    with pytest.raises(ManagedFilesError) as exc:
        service.create_directory(str(file_target / "child"))
    assert _code(exc) == "conflict"

    with pytest.raises(ManagedFilesError) as exc:
        service.create_directory(str(home / ".ssh" / "new"))
    assert _code(exc) == "path_forbidden"
    assert not (home / ".ssh").exists()
    outside = tmp_path / "outside-dir"
    with pytest.raises(ManagedFilesError) as exc:
        service.create_directory(str(outside))
    assert _code(exc) == "path_forbidden"
    assert not outside.exists()


def _temp_files(directory: Path) -> list[Path]:
    return [
        path
        for path in directory.rglob("*")
        if path.name.startswith(".hermes-upload-")
    ]


def test_upload_commits_atomically_and_returns_entry(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    target = home / "nested" / "new" / "upload.txt"
    session = service.begin_upload(str(target), 11)
    assert session.path == str(target)
    assert session.write(b"hello ") == 6
    assert session.write(b"world") == 5
    entry = session.commit()
    assert target.read_bytes() == b"hello world"
    assert entry == {
        "name": "upload.txt",
        "path": str(target),
        "is_directory": False,
        "size": 11,
        "mtime": target.stat().st_mtime,
        "mime_type": "text/plain",
    }
    assert _temp_files(home) == []
    listing_entry = next(
        item
        for item in service.list_directory(str(target.parent))["entries"]
        if item["name"] == "upload.txt"
    )
    assert listing_entry == entry


def test_upload_long_target_name_uses_short_random_temp(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    name = "a" * 240 + ".txt"
    assert len(name) == 244
    target = home / name
    content = b"long-name-content"
    session = service.begin_upload(str(target), len(content))
    temps = _temp_files(home)
    assert len(temps) == 1
    assert temps[0].name.startswith(".hermes-upload-")
    assert len(temps[0].name) < 64
    assert name not in temps[0].name
    session.write(content)
    entry = session.commit()
    assert target.read_bytes() == content
    assert entry["name"] == name
    assert entry["path"] == str(target)
    assert entry["size"] == len(content)
    assert _temp_files(home) == []


def test_upload_replaces_existing_and_preserves_mode(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    target = _write(home / "config.txt", b"old")
    target.chmod(0o640)
    session = service.begin_upload(str(target), 3)
    session.write(b"new")
    entry = session.commit()
    assert target.read_bytes() == b"new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert entry["size"] == 3


def test_aborted_upload_preserves_destination_and_cleans_temp(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    target = _write(home / "keep.txt", b"original")
    session = service.begin_upload(str(target), 20)
    session.write(b"replacement")
    assert _temp_files(home)
    session.abort()
    assert target.read_bytes() == b"original"
    assert _temp_files(home) == []
    session.abort()
    with pytest.raises(ManagedFilesError) as exc:
        session.write(b"x")
    assert _code(exc) == "io_error"
    with pytest.raises(ManagedFilesError) as exc:
        session.commit()
    assert _code(exc) == "io_error"


def test_upload_rejections_before_writing(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    too_big = home / "too-big.bin"
    with pytest.raises(ManagedFilesError) as exc:
        service.begin_upload(str(too_big), MAX_MANAGED_FILE_BYTES + 1)
    assert _code(exc) == "file_too_large"
    assert not too_big.exists()
    assert not too_big.parent.joinpath(".too-big.bin.").exists()
    assert _temp_files(home) == []

    existing_dir = home / "adir"
    existing_dir.mkdir()
    with pytest.raises(ManagedFilesError) as exc:
        service.begin_upload(str(existing_dir), 1)
    assert _code(exc) == "conflict"
    assert _temp_files(home) == []

    with pytest.raises(ManagedFilesError) as exc:
        service.begin_upload(str(home), 1)
    assert _code(exc) == "conflict"

    with pytest.raises(ManagedFilesError) as exc:
        service.begin_upload(str(home / ".env"), 1)
    assert _code(exc) == "path_forbidden"
    with pytest.raises(ManagedFilesError) as exc:
        service.begin_upload(str(tmp_path / "outside.txt"), 1)
    assert _code(exc) == "path_forbidden"
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    escape = home / "escape-dir"
    escape.symlink_to(outside_dir)
    with pytest.raises(ManagedFilesError) as exc:
        service.begin_upload(str(escape / "new.txt"), 1)
    assert _code(exc) == "path_forbidden"
    assert list(outside_dir.iterdir()) == []


def test_upload_write_limit_and_incomplete_commit(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    target = home / "target.txt"
    session = service.begin_upload(str(target), 3)
    with pytest.raises(ManagedFilesError) as exc:
        session.write(b"four")
    assert _code(exc) == "file_too_large"
    assert not target.exists()
    assert _temp_files(home) == []

    existing = _write(home / "existing.txt", b"original")
    partial = service.begin_upload(str(existing), 5)
    partial.write(b"ab")
    with pytest.raises(ManagedFilesError) as exc:
        partial.commit()
    assert _code(exc) == "io_error"
    assert existing.read_bytes() == b"original"
    assert _temp_files(home) == []


def test_delete_path_rules(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    file_path = _write(home / "remove.txt")
    assert service.delete_path(str(file_path)) == {
        "path": str(file_path),
        "deleted": True,
    }
    assert not file_path.exists()

    target = _write(home / "target.txt", b"keep")
    link = home / "link.txt"
    link.symlink_to(target)
    result = service.delete_path(str(link))
    assert result["path"] == str(link)
    assert not link.exists()
    assert target.exists()

    dangling = home / "dangling"
    dangling.symlink_to(home / "missing")
    service.delete_path(str(dangling))
    assert not dangling.exists()
    assert not dangling.is_symlink()

    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(home / "missing"))
    assert _code(exc) == "not_found"

    non_empty = home / "tree"
    _write(non_empty / "child" / "file.txt")
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(non_empty))
    assert _code(exc) == "directory_not_empty"
    assert (non_empty / "child" / "file.txt").exists()

    empty = home / "empty"
    empty.mkdir()
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(empty))
    assert _code(exc) == "directory_not_empty"
    assert empty.exists()

    assert service.delete_path(str(non_empty), True) == {
        "path": str(non_empty),
        "deleted": True,
    }
    assert not non_empty.exists()


def test_delete_protected_roots_and_sensitive_paths(tmp_path: Path) -> None:
    served = tmp_path / "served"
    served.mkdir()
    _write(served / "keep.txt")
    service, home = _service(tmp_path, served=served)
    _write(home / ".env", b"SECRET=1")
    _write(home / ".ssh" / "id_rsa", b"key")

    for protected in (home, served, Path("/")):
        with pytest.raises(ManagedFilesError) as exc:
            service.delete_path(str(protected), recursive=True)
        assert _code(exc) == "path_forbidden"
    assert home.exists()
    assert served.exists()
    assert (served / "keep.txt").exists()

    for sensitive in (home / ".env", home / ".ssh", home / ".ssh" / "id_rsa"):
        with pytest.raises(ManagedFilesError) as exc:
            service.delete_path(str(sensitive), recursive=True)
        assert _code(exc) == "path_forbidden"
    assert (home / ".env").exists()
    assert (home / ".ssh" / "id_rsa").exists()

    locked = tmp_path / "locked"
    locked.mkdir()
    _write(locked / "file.txt")
    locked_service = ManagedFiles.from_environment(
        env={"HOME": str(home), "HERMES_DASHBOARD_FILES_ROOT": str(locked)}
    )
    with pytest.raises(ManagedFilesError) as exc:
        locked_service.delete_path(str(locked), recursive=True)
    assert _code(exc) == "path_forbidden"
    assert (locked / "file.txt").exists()


def test_delete_refuses_ancestor_of_allowed_root(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    project = home / "project"
    nested_served = project / "served"
    nested_served.mkdir(parents=True)
    _write(nested_served / "file.txt")
    service = ManagedFiles.from_environment(
        served_root=nested_served, env={"HOME": str(home)}
    )
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(project), recursive=True)
    assert _code(exc) == "path_forbidden"
    assert (nested_served / "file.txt").exists()


def test_recursive_delete_refuses_sensitive_descendants(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    _write(home / ".ssh" / "id_rsa", b"key")

    project_env = home / "project-env"
    env_file = _write(project_env / "nested" / ".env", b"SECRET=1")
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(project_env), recursive=True)
    assert _code(exc) == "path_forbidden"
    assert env_file.read_bytes() == b"SECRET=1"

    project_ssh = home / "project-ssh"
    ssh_key = _write(project_ssh / "config" / ".ssh" / "id_rsa", b"key")
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(project_ssh), recursive=True)
    assert _code(exc) == "path_forbidden"
    assert ssh_key.read_bytes() == b"key"

    project_link = home / "project-link"
    project_link.mkdir()
    _write(project_link / "ok.txt", b"keep")
    leak = project_link / "nested" / "alias"
    leak.parent.mkdir()
    leak.symlink_to(home / ".ssh")
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(project_link), recursive=True)
    assert _code(exc) == "path_forbidden"
    assert leak.is_symlink()
    assert (project_link / "ok.txt").read_bytes() == b"keep"
    assert (home / ".ssh" / "id_rsa").exists()

    # Resolution into a home credential store through a store symlink is caught too.
    resolved_home = tmp_path / "home-resolved"
    resolved_home.mkdir()
    _write(resolved_home / "keys" / "id_rsa", b"key")
    (resolved_home / ".ssh").symlink_to(resolved_home / "keys")
    service_resolved = ManagedFiles.from_environment(
        env={"HOME": str(resolved_home)}
    )
    project_resolved = resolved_home / "project"
    project_resolved.mkdir()
    alias = project_resolved / "alias"
    alias.symlink_to(resolved_home / "keys" / "id_rsa")
    with pytest.raises(ManagedFilesError) as exc:
        service_resolved.delete_path(str(project_resolved), recursive=True)
    assert _code(exc) == "path_forbidden"
    assert alias.is_symlink()
    assert (resolved_home / "keys" / "id_rsa").exists()


def test_recursive_delete_refuses_escaping_symlink_descendant(tmp_path: Path) -> None:
    service, home = _service(tmp_path)
    outside = _write(tmp_path / "outside-secret", b"outside")
    project = home / "project"
    project.mkdir()
    _write(project / "file.txt", b"keep")
    (project / "escape").symlink_to(outside)
    (project / "escape-dangling").symlink_to(tmp_path / "outside-missing")
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(project), recursive=True)
    assert _code(exc) == "path_forbidden"
    assert (project / "file.txt").read_bytes() == b"keep"
    assert (project / "escape").is_symlink()
    assert (project / "escape-dangling").is_symlink()
    assert outside.read_bytes() == b"outside"


def test_dashboard_lock_rejects_relative_and_unknown_user_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.chdir(tmp_path)
    for raw in ("relative-locked-root", "./relative-too", "~no_such_user_xyz123/locked"):
        with pytest.raises(ManagedFilesError) as exc:
            ManagedFiles.from_environment(
                env={
                    "HOME": str(home),
                    "HERMES_DASHBOARD_FILES_ROOT": raw,
                }
            )
        assert _code(exc) == "invalid_path"
    assert not (tmp_path / "relative-locked-root").exists()
    assert not (tmp_path / "relative-too").exists()


# 4. Errors, exports, and Hermes-free module


def test_error_codes_are_stable() -> None:
    expected = {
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
    assert ManagedFilesError.CODES == expected
    for code in expected:
        error = ManagedFilesError(code)
        assert error.code == code
        assert str(error) == code
    with pytest.raises(ValueError):
        ManagedFilesError("unknown_code")


def test_unexpected_oserror_maps_to_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, home = _service(tmp_path)
    _write(home / "file.txt", b"data")

    def fail(*args, **kwargs):
        raise OSError("boom at /secret/host/path")

    monkeypatch.setattr(managed_files_module.os, "scandir", fail)
    with pytest.raises(ManagedFilesError) as exc:
        service.list_directory()
    assert _code(exc) == "io_error"
    assert "secret" not in str(exc.value)

    monkeypatch.undo()
    session = service.begin_upload(str(home / "out.txt"), 4)
    session.write(b"abcd")
    monkeypatch.setattr(managed_files_module.shutil, "rmtree", fail)
    tree = home / "tree2"
    tree.mkdir()
    with pytest.raises(ManagedFilesError) as exc:
        service.delete_path(str(tree), recursive=True)
    assert _code(exc) == "io_error"
    assert tree.exists()
    session.abort()


def test_package_exports_managed_files_api() -> None:
    import hermes_channel_common

    assert hermes_channel_common.ManagedFiles is ManagedFiles
    assert hermes_channel_common.ManagedFilesPolicy is ManagedFilesPolicy
    assert hermes_channel_common.ManagedFilesError is ManagedFilesError
    for name in ("ManagedFiles", "ManagedFilesPolicy", "ManagedFilesError"):
        assert name in hermes_channel_common.__all__


def test_managed_files_module_has_no_hermes_imports() -> None:
    source = Path(managed_files_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            roots = {str(node.module or "").split(".")[0]}
        else:
            continue
        assert "gateway" not in roots
        assert "hermes_cli" not in roots
