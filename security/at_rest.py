"""Encryption at rest and integrity tags. Threat model 4.3 (TUT-49).

One master key, kept in the OS keychain, never on disk. Two keys are derived
from it, so no key does two jobs:

- an AES-256-GCM key that seals the index files and the stored documents, and
- an HMAC-SHA256 key that signs the manifest, which stays readable JSON because
  it holds metadata only, but can no longer be rewritten without the key.

GCM is authenticated encryption, so sealing is also the integrity check: one
changed byte, or a file moved into another file's place, fails to open rather
than decrypting to something plausible. Every sealed blob is

    b"TQB1" | 12-byte random nonce | ciphertext and tag

and the associated data is b"TQB1" + `context`. The context names what the blob
is (an index file and its generation, or a document id), which is what makes a
swap fail.

No keychain means refusal. There is deliberately no key-file fallback: a key
stored beside the data it protects protects nothing. Tests install an in-memory
provider through set_key_provider(); the application never does.

Errors carry fixed strings and are raised outside except blocks, like every
other module here (tests/test_leak_invariants.py).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets
from typing import Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MAGIC = b"TQB1"
NONCE_BYTES = 12
TAG_BYTES = 16
KEY_BYTES = 32

KEYCHAIN_SERVICE = "TutorAndQuizBot"
KEYCHAIN_ITEM = "master-key-v1"

# HKDF "info" labels. Changing either orphans everything sealed or signed.
_ENCRYPTION_INFO = b"tqb/aes-gcm/v1"
_SIGNING_INFO = b"tqb/manifest-hmac/v1"

MESSAGE_KEY_UNAVAILABLE = (
    "The encryption key could not be read from the system keychain. Unlock the "
    "keychain, or make sure one is available, and try again."
)
MESSAGE_TAMPERED = (
    "Stored data failed its integrity check. It may have been modified or "
    "damaged. Run --verify for details."
)


class AtRestFailed(Exception):
    """Sealing, opening or signing could not complete. Fixed message only."""


class KeyUnavailable(AtRestFailed):
    """No usable master key. The caller refuses; it never falls back."""

    def __init__(self) -> None:
        super().__init__(MESSAGE_KEY_UNAVAILABLE)


class Tampered(AtRestFailed):
    """A sealed blob did not authenticate, or is not a sealed blob at all."""

    def __init__(self) -> None:
        super().__init__(MESSAGE_TAMPERED)


class KeyProvider(Protocol):
    """Where the 32-byte master key comes from. The seam tests replace."""

    def master_key(self) -> bytes: ...


class KeychainKeyProvider:
    """The master key in the OS keychain, created on first use.

    Cached in memory once read, for the life of the process: the threat model
    accepts that a running app holds its key (4.4).
    """

    def __init__(self, service: str = KEYCHAIN_SERVICE, item: str = KEYCHAIN_ITEM):
        self.service = service
        self.item = item
        self._key: bytes | None = None

    def master_key(self) -> bytes:
        if self._key is None:
            self._key = self._read_or_create()
        return self._key

    def _read_or_create(self) -> bytes:
        stored = _keychain_call(lambda: _keyring().get_password(self.service, self.item))
        if stored is None:
            fresh = base64.b64encode(secrets.token_bytes(KEY_BYTES)).decode("ascii")
            _keychain_call(lambda: _keyring().set_password(self.service, self.item, fresh))
            # Read back rather than trusting the write: a backend that accepts
            # the set and stores nothing would otherwise hand out a key that
            # vanishes with the process, and everything sealed with it.
            stored = _keychain_call(
                lambda: _keyring().get_password(self.service, self.item)
            )
            if stored != fresh:
                raise KeyUnavailable()
        return _decode_key(stored)


class StaticKeyProvider:
    """A fixed key held in memory. For tests only; the app never builds one."""

    def __init__(self, key: bytes | None = None):
        self._key = key if key is not None else secrets.token_bytes(KEY_BYTES)
        if len(self._key) != KEY_BYTES:
            raise ValueError("key must be 32 bytes")

    def master_key(self) -> bytes:
        return self._key


_provider: KeyProvider = KeychainKeyProvider()


def set_key_provider(provider: KeyProvider) -> KeyProvider:
    """Install `provider` and return the previous one, so a test can restore it."""
    global _provider
    previous, _provider = _provider, provider
    return previous


def key_provider() -> KeyProvider:
    return _provider


# ---------------------------------------------------------------------------
# Sealing
# ---------------------------------------------------------------------------


def seal(plaintext: bytes, context: bytes) -> bytes:
    """Encrypt and authenticate `plaintext`, bound to `context`."""
    nonce = secrets.token_bytes(NONCE_BYTES)
    ciphertext = AESGCM(_derived(_ENCRYPTION_INFO)).encrypt(
        nonce, plaintext, MAGIC + context
    )
    return MAGIC + nonce + ciphertext


def unseal(blob: bytes, context: bytes) -> bytes:
    """The plaintext of a blob sealed under `context`, or Tampered.

    KeyUnavailable passes through: a missing key is not evidence of tampering,
    and the two need different remedies.
    """
    if not is_sealed(blob) or len(blob) < len(MAGIC) + NONCE_BYTES + TAG_BYTES:
        raise Tampered()
    key = _derived(_ENCRYPTION_INFO)
    nonce = blob[len(MAGIC) : len(MAGIC) + NONCE_BYTES]
    ciphertext = blob[len(MAGIC) + NONCE_BYTES :]

    failed = False
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, MAGIC + context)
    except InvalidTag:
        failed = True
    if failed:
        raise Tampered()


def is_sealed(blob: bytes) -> bool:
    """True when `blob` starts like a sealed blob. Not an integrity check."""
    return blob.startswith(MAGIC)


# ---------------------------------------------------------------------------
# Signing
# ---------------------------------------------------------------------------


def sign(data: bytes) -> str:
    """HMAC-SHA256 of `data` under the derived signing key, as hex."""
    return hmac.new(_derived(_SIGNING_INFO), data, hashlib.sha256).hexdigest()


def check_signature(data: bytes, tag: object) -> bool:
    """True when `tag` is the signature of `data`. Constant-time comparison."""
    if not isinstance(tag, str):
        return False
    return hmac.compare_digest(sign(data), tag)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _derived(info: bytes) -> bytes:
    """A 32-byte subkey of the master key for one purpose."""
    master = _provider.master_key()
    return HKDF(
        algorithm=hashes.SHA256(), length=KEY_BYTES, salt=None, info=info
    ).derive(master)


def _keyring():
    import keyring

    return keyring


def _keychain_call(call):
    """Run one keyring call; any failure becomes KeyUnavailable.

    Covers the fail backend (no keychain at all), a locked keychain, a denied
    prompt, and a broken backend alike. The exception is never bound: backend
    errors can name the service and the user.
    """
    failed = False
    try:
        return call()
    except Exception:
        failed = True
    if failed:
        raise KeyUnavailable()


def _decode_key(stored: object) -> bytes:
    """The stored key decoded and length-checked, or KeyUnavailable.

    A malformed key is refused, never replaced: overwriting it would make every
    sealed file unreadable for good.
    """
    if not isinstance(stored, str):
        raise KeyUnavailable()
    failed = False
    key = b""
    try:
        key = base64.b64decode(stored, validate=True)
    except (binascii.Error, ValueError):
        failed = True
    if failed or len(key) != KEY_BYTES:
        raise KeyUnavailable()
    return key
