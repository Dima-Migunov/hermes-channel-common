# hermes-channel-common

Shared Hermes-facing core for the Hermes Agent channel plugins
`hermes-iroh-channel` and `hermes-ygg-channel`. A channel plugin supplies only
what differs: platform name, label, hint, tool namespace, stream-source
resolver, transport, sidecar, and manifest.

The library imports and tests in a plain Python environment with no Hermes
installation. `gateway.*` and `hermes_cli.*` are imported only inside functions
that guard them and fall back when the symbol is missing.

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
    version_range: ">=0.1,<0.2"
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
    names.py             # platform/tool namespacing helpers
    payload.py           # bounding, clipping, redaction, size
    tool_stream.py       # tool-call tracking and frame collection
    ui_sessions.py       # UI session/call registries, clarify bridge
    metadata.py          # response metadata, model and command catalogs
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
