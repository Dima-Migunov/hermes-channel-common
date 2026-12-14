"""Streamed hashing matches hashlib for any file size."""

from __future__ import annotations

import hashlib
from pathlib import Path

from hermes_channel_common.hashing import sha256_file


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    payload = b"hermes-channel-common" * 1000
    target = tmp_path / "payload.bin"
    target.write_bytes(payload)
    assert sha256_file(target) == hashlib.sha256(payload).hexdigest()


def test_sha256_file_empty(tmp_path: Path) -> None:
    target = tmp_path / "empty.bin"
    target.write_bytes(b"")
    assert sha256_file(target) == hashlib.sha256(b"").hexdigest()
