# hermes-channel-common

Shared Hermes-facing core for the Hermes Agent channel plugins
`hermes-iroh-channel` and `hermes-ygg-channel`. A channel plugin supplies only
what differs: platform name, label, hint, tool namespace, stream-source
resolver, transport, sidecar, and manifest.

The library imports and tests in a plain Python environment with no Hermes
installation. `gateway.*`, `hermes_cli.*`, and `agent.reasoning_effort` are
imported only inside functions that guard them and fall back when a symbol is
missing.

## Reasoning modes

The model catalog passes through mode data supplied by the public accessors:
`modes` on picker rows and `mode` on session settings. When the accessors omit
modes for the active model, or omit the current mode, the catalog derives
them through guarded, read-only Hermes lookups: `offered_effort_levels` for the
active route's levels and the gateway runner's
`_resolve_session_reasoning_config` for the effective level. Derived levels are
attached only to the active model's provider row and only when Hermes offers
more than one level; a derived current mode is emitted only when it is among
the offered levels. Accessor-provided `modes` and `mode` always take precedence.
Every Hermes import is lazy, and missing or failing helpers leave the catalog
exactly as the accessors built it.

## Image previews

`hermes_channel_common.preview.image_preview_base64(path, mime)` turns a
served raster image (`image/png`, `image/jpeg`, `image/gif`, or `image/webp`)
into a bounded standard-base64 JPEG thumbnail for `file_ref` offers. To
generate a preview, the source must be a readable regular file of at most
16 MiB, with each edge at most 8192 px and at most 16,000,000 total pixels.
The helper applies EXIF orientation, flattens transparency onto white, uses
the first frame of animated images, resizes without upscaling to a longest
edge of at most 640 px, and adaptively encodes down to at most 24 KiB raw JPEG
/ 32768 base64 characters.

Preview generation fails open: unsupported MIME types, out-of-limit files,
corrupt images, unavailable Pillow, and encoding failures all return `None`
without raising or modifying the source file. Callers in async code should run
the helper through `asyncio.to_thread`. The module and bound constants
(`PREVIEW_SOURCE_MAX_BYTES`, `PREVIEW_SOURCE_MAX_EDGE`,
`PREVIEW_SOURCE_MAX_PIXELS`, `PREVIEW_MAX_EDGE`, `PREVIEW_MAX_JPEG_BYTES`,
`PREVIEW_MAX_BASE64_CHARS`) are also re-exported from the package root.

## Managed files

`hermes_channel_common.managed_files` is the shared, Hermes-free policy and
filesystem service behind the channel plugins' managed-files feature. Channel
plugins build one service at startup and call it from worker threads:

```python
from hermes_channel_common import ManagedFiles, ManagedFilesError

files = ManagedFiles.from_environment(served_root=optional_served_dir)
```

`ManagedFiles.from_environment(served_root=None, *, env=None)` reads the
process environment unless an explicit mapping is passed and resolves the
allowed roots:

- Without a lock, the roots are the resolved home directory labelled `Home`
  and, when `served_root` is an existing readable directory distinct from
  home, that directory labelled `Served files`. Listings default to `Home`
  and `can_change_path` is `true`; a missing, unset, or unreadable served root
  is omitted.
- `HERMES_DASHBOARD_FILES_ROOT` replaces the set with that single locked root
  labelled `Files` (created when missing) and `can_change_path: false`.
  Relative values and unknown-user `~name` paths fail `invalid_path`.
- Otherwise a `HERMES_HOME` that resolves to `/opt/data` locks the policy to
  that single `Files` root with `can_change_path: false`; if the directory is
  absent on the host, the policy still locks to it and operations fail closed.
- Without a lock and with no readable home directory, no policy is produced:
  `from_environment` raises `ManagedFilesError`.

Paths are confined to the allowed roots after symlink resolution. Blank or
missing paths select the default path; NUL bytes, `..` segments, relative
paths, and paths over 4096 UTF-8 bytes fail `invalid_path`; canonical targets
outside every allowed root fail `path_forbidden`. Sensitive credential paths
are hidden from listings and refused with `path_forbidden` for reads, uploads,
directory creation, and deletion, case-insensitively; recursive directory
deletion refuses a tree with any sensitive descendant or escaping symlink
before removing anything. The snapshot denylist
covers `.env`, `.env.*`, `.envrc`, Hermes credential basenames (`auth.json`,
`auth.lock`, `.anthropic_oauth.json`, `google_*.json`,
`webhook_subscriptions.json`, `vault.*`, `credentials`), home credential
files (`.netrc`, `_netrc`, `.pgpass`, `.npmrc`, `.pypirc`,
`.git-credentials`), credential directory components (`.ssh`, `.aws`,
`.gnupg`, `.kube`, `.docker`, `.azure`, `.config/gh`, `.config/gcloud`), and
resolved home credential stores.

Limits: files are capped at `MAX_MANAGED_FILE_BYTES` (100 MiB), listings at
`MAX_LISTING_ENTRIES` (1000) entries and `MAX_LISTING_BYTES` (256 KiB compact
UTF-8 JSON), and caller paths at `MAX_PATH_BYTES` (4096).

Operations return plain wire-shaped dicts:

- `list_directory(path=None)` returns canonical `path`, nullable `parent`
  (null at a root or outside every allowed root), `can_change_path`, ordered
  `roots` as `{"label", "path"}` pairs, and `entries` sorted directories-first
  then case-insensitively by name. Each entry has `name`, `path`,
  `is_directory`, optional `broken_link: true` (with null size, mtime, and
  MIME type for a dangling symlink whose target stays inside an allowed root),
  `size`, `mtime`, and `mime_type`. Symlink entries whose canonical target
  leaves every allowed root are hidden. `truncated: true` is present only when
  entries were omitted.
- `open_read(path)` returns a dict with `path`, `name` (basename), `size`,
  `mime_type` (default `application/octet-stream`), and an open binary
  `handle`; it also supports attribute access and context-manager closing.
  Missing paths fail `not_found`, non-regular paths `not_a_file`, files over
  100 MiB `file_too_large`. The handle is opened once and validated with
  `fstat`, so callers stream bounded chunks without loading the file.
- `begin_upload(path, size)` validates path and declared size before creating
  a sibling temporary file (a short random `.hermes-upload-*` name) and
  returns a session with `write(chunk)`, `commit()`, and `abort()`. Parents are
  created as needed. `commit()` fsyncs and atomically replaces the destination,
  returning listing-compatible entry metadata (`name`, `path`, `is_directory`,
  `size`, `mtime`, `mime_type`); `abort()` or any failure removes the temporary
  file and leaves an existing destination unchanged. Existing directories
  conflict; sizes above 100 MiB fail `file_too_large` before any temporary file
  is created.
- `create_directory(path)` creates missing parents, succeeds on an existing
  directory, returns listing-compatible entry metadata, and fails `conflict`
  on a non-directory target.
- `delete_path(path, recursive=False)` removes regular files and symlinks.
  Directories require `recursive=True`; without it deletion fails
  `directory_not_empty`. Recursive deletion pre-scans the tree without
  following symlinks and fails `path_forbidden` without removing anything when
  the target or any descendant is sensitive or a symlink escapes every allowed
  root; otherwise it removes the tree. The filesystem root, every allowed
  policy root, and sensitive paths fail `path_forbidden`; missing paths fail
  `not_found`.

`ManagedFilesError` carries exactly one stable `code`: `invalid_path`,
`path_forbidden`, `not_found`, `not_a_file`, `not_a_directory`, `conflict`,
`directory_not_empty`, `file_too_large`, or `io_error`. Unexpected filesystem
errors map to `io_error`; messages are local diagnostics only and transports
should send only the code.

## Install

The repository is a plain PEP 621 Python package named `hermes-channel-common`
(`hermes_channel_common`), built from `src/` by `pyproject.toml`. It is not a
Hermes plugin: there is no plugin manifest or plugin entry point. It installs
and builds in a plain Python environment with no Hermes installation.

Channel plugins consume it as a floating Python dependency: a normal
requirement in `project.dependencies` and a git source in
`[tool.uv.sources]`:

```toml
[project]
dependencies = [
    "hermes-channel-common>=0.5",
]

[tool.uv.sources]
hermes-channel-common = { git = "https://github.com/Dima-Migunov/hermes-channel-common.git" }
```

The source has no `rev`, `tag`, or `branch`, so each workspace resolution locks
the repository's default-branch HEAD. Do not declare a direct `git+https://...`
URL in `project.dependencies`: Hermes PM strips direct-URL requirements from
the install set, while `[tool.uv.sources]` is preserved.

## Layout

```
app/
  pyproject.toml         # PEP 621 package metadata (src/ layout)
  src/hermes_channel_common/
    results.py           # compact {"ok": ...} tool results
    state.py             # owner-only state permission repair
    hashing.py           # streamed SHA-256
    preview.py           # bounded raster image previews for file offers
    managed_files.py     # managed-files root policy, listings, reads, uploads, deletes
    names.py             # platform/tool namespacing helpers
    payload.py           # bounding, clipping, redaction, size
    tool_stream.py       # tool-call tracking and frame collection
    ui_sessions.py       # UI session/call registries, clarify bridge
    metadata.py          # response metadata, model and command catalogs
    reasoning_modes.py   # guarded Hermes reasoning-mode fallback
    adapter.py           # mixin core, registration, delivery
  tests/
```

A plugin keeps its transport, managed sidecars, manifest, per-platform
constants, and the thin `ChannelService` / `build_adapter_class` that pass the
platform contract and override the methods touching the transport.

## Develop

```bash
cd app
capped python3 -m pytest -q       # 40% CPU quota keeps the laptop cool
PYTHONPATH=src python3 -c "import hermes_channel_common"
uv build                          # sdist + wheel (python3 -m build is absent here)
python3 -m compileall -q .
```

A consumer's local test run adds this checkout's `src/` to its pytest
`pythonpath`; on a host the package comes from the consumer's floating git
dependency.

## Payload limits

Arguments handed to Hermes or to a client are bounded before transmission:

| limit   | ordinary tool | channel UI tool |
|---------|---------------|-----------------|
| bytes   | 15360 (15 KiB) | 256000 (250 KiB) |
| string  | 2048 bytes    | 204800 bytes    |
| keys    | 24            | 256             |
| items   | 24            | 256             |
| depth   | 4             | 16              |

Markers: `[truncated]`, `[omitted]`, `[redacted]`, `[unsupported]`; a clipped
string ends with `…`. JSON size counts compact UTF-8 bytes and rejects a
non-finite float instead of producing a size.
