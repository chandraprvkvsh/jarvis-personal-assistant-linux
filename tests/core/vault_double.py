"""Stdlib test double for the vault's AEAD backend (HMAC-SHA256 keystream + HMAC tag). Tests only: not a shipped cipher."""

from __future__ import annotations

import hashlib
import hmac
import os


def _stream(key: bytes, nonce: bytes, n: int) -> bytes:
    out = b""
    ctr = 0
    while len(out) < n:
        out += hmac.new(key, b"ks" + nonce + ctr.to_bytes(8, "big"), hashlib.sha256).digest()
        ctr += 1
    return out[:n]


class DoubleBackend:
    name = "test-double-hmac"

    def __init__(self, fail_after: int | None = None) -> None:
        self.fail_after = fail_after
        self.encrypted = 0

    def encrypt(self, key: bytes, plaintext: bytes, aad: bytes) -> bytes:
        if self.fail_after is not None and self.encrypted >= self.fail_after:
            raise RuntimeError("simulated crash during rotation")
        self.encrypted += 1
        nonce = os.urandom(12)
        ct = bytes(a ^ b for a, b in zip(plaintext, _stream(key, nonce, len(plaintext)), strict=True))
        tag = hmac.new(key, b"tag" + nonce + aad + ct, hashlib.sha256).digest()
        return nonce + ct + tag

    def decrypt(self, key: bytes, blob: bytes, aad: bytes) -> bytes:
        if len(blob) < 12 + 32:
            raise ValueError("too short")
        nonce, ct, tag = blob[:12], blob[12:-32], blob[-32:]
        want = hmac.new(key, b"tag" + nonce + aad + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, want):
            raise ValueError("authentication failed")
        return bytes(a ^ b for a, b in zip(ct, _stream(key, nonce, len(ct)), strict=True))
