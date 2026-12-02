"""Explicit model download with sha256 verification. Only runs when the user asks (`fetch`)."""

from __future__ import annotations

import hashlib
import os
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

_ALLOWED_SCHEMES = ("https", "file")
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


class FetchError(RuntimeError):
    pass


def fetch(url: str, sha256: str, dest: Path, chunk: int = 1 << 20) -> str:
    """Download url to dest (via temp file + rename) if its sha256 matches. Returns digest."""
    if urlparse(url).scheme not in _ALLOWED_SCHEMES:
        raise FetchError(f"unsupported URL scheme (allowed: {', '.join(_ALLOWED_SCHEMES)})")
    if not _SHA256.match(sha256):
        raise FetchError("sha256 must be 64 hex characters")
    expected = sha256.lower()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
            while block := resp.read(chunk):
                digest.update(block)
                f.write(block)
        if digest.hexdigest() != expected:
            raise FetchError(f"sha256 mismatch: expected {expected}, got {digest.hexdigest()}")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return expected
