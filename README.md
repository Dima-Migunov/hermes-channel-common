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

## Install

The repository is a standalone Hermes plugin (`kind: standalone`): its
`pyproject.toml` builds the `hermes_channel_common` package, and PM installs
that package into the shared uv workspace when the plugin is enabled. Direct
URL requirements (`git+https://…`) are refused by PM, so the library is never
declared in a consumer's `pyproject.toml`.

```bash
hermes plugins install Dima-Migunov/hermes-channel-common --ref <40-char sha> --yes-deps --enable
hermes gateway restart
```

A channel plugin requires it in `plugin.yaml`:

```yaml
requires_plugins:
  - id: hermes-channel-common
    version_range: ">=0.5,<0.6"
```

`requires_plugins` orders plugin loading so the library package exists before
the channel adapter registers. The version range is advisory: a missing or
out-of-range library logs a warning at load, and the channel adapter's
registration then fails with a clear import error instead of loading half its
code.

## Layout

```
app/
  plugin.yaml            # kind: standalone; PM installs the package
  __init__.py            # no-op register(ctx)
  src/hermes_channel_common/
    results.py           # compact {"ok": ...} tool results
    state.py             # owner-only state permission repair
    hashing.py           # streamed SHA-256
    preview.py           # bounded raster image previews for file offers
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
`pythonpath`; the stand gets the package through the plugin install only.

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
