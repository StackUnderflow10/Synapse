"""
Canonical UTF-8 LF text handling and SHA-256 integrity helpers for benchmark artifacts.
"""
import hashlib
import re
from pathlib import Path

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def canonicalize_text(text: str) -> str:
    """Normalize CRLF and lone CR to LF without altering any other characters."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_canonical_text(path: str | Path) -> str:
    """Read raw UTF-8 bytes and return canonical LF-normalized text."""
    raw = Path(path).read_bytes()
    return canonicalize_text(raw.decode("utf-8"))


def write_canonical_text(path: str | Path, text: str) -> str:
    """Canonicalize text to LF and write UTF-8 bytes directly (no platform newline translation)."""
    canonical = canonicalize_text(text)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(canonical.encode("utf-8"))
    return canonical


def compute_canonical_sha256(text: str) -> str:
    """Compute lowercase SHA-256 hex digest of canonical LF UTF-8 text."""
    canonical = canonicalize_text(text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_valid_sha256_hex(value: object) -> bool:
    """Return True iff value is a 64-character lowercase hexadecimal string."""
    return isinstance(value, str) and bool(SHA256_HEX_RE.match(value))
