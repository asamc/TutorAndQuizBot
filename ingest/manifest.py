"""Document identity, integrity and storage.

Holds the SHA-256 of every ingested document, so later tampering is detectable
rather than silently used. Three decisions behind that:

- The manifest lives outside data/. One stored beside the documents could be
  rewritten by anyone able to tamper with them, making the check theatre.
- Storage names come from the hash, not the filename: path safety and the
  duplicate check from one decision.
- The bytes are hashed as received, before parsing. Hashing anything derived
  compares against an artifact that was never on disk.

Two protections on top, from the keychain key (security/at_rest.py, TUT-49):

- **Stored documents are sealed** with AES-256-GCM under the context
  `document/<doc_id>`, so the original bytes are unreadable without the key and
  a file renamed onto another document's id fails to open.
- **The manifest is signed.** It stays readable JSON, since it holds metadata
  only, but carries an HMAC over its entries. Living outside data/ raised the
  bar for rewriting the recorded hashes; the signature makes it require the key.

See docs/ingest-pipeline.md 4.1 and 4.3.
"""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from ingest.validator import ACCEPTED_SUFFIXES, declared_suffix
from security import at_rest

# Outside data/ by design. Owner-only: it is a small target that invalidates a
# whole control.
MANIFEST_DIR = Path.home() / ".tutorandquizbot"
MANIFEST_PATH = MANIFEST_DIR / "manifest.json"

# Every write under data/ happens in this module, so the R2 permission and
# gitignore story can be audited in one place. Interface doc 2.
DOCUMENT_DIR = Path("data/documents")

# 2: signed, entries nested under "entries". 1 was a bare, unsigned dict.
FORMAT_VERSION = 2

MESSAGE_MANIFEST_TAMPERED = (
    "The record of ingested documents failed its integrity check. It may have "
    "been edited. Run --verify, or start over with --reset-store."
)
MESSAGE_LEGACY_MANIFEST = (
    "The record of ingested documents was written by an older, unsigned "
    "version. Run `python -m ingest.cli --reset-store`, then ingest your "
    "documents again."
)


class ManifestTampered(at_rest.AtRestFailed):
    """The manifest's signature is missing or does not match its entries."""

    def __init__(self) -> None:
        super().__init__(MESSAGE_MANIFEST_TAMPERED)


class LegacyManifest(at_rest.AtRestFailed):
    """A format-1 manifest: unsigned, so it cannot be trusted or upgraded."""

    def __init__(self) -> None:
        super().__init__(MESSAGE_LEGACY_MANIFEST)


def document_id(data: bytes) -> str:
    """SHA-256 hex digest of the bytes as received. The document's identity."""
    return hashlib.sha256(data).hexdigest()


def storage_name(data: bytes, filename: str) -> str:
    """Path-safe name for storing this document, derived from document_id.

    `filename` is user input -- '../../.ssh/authorized_keys', absolute paths,
    Windows reserved names, embedded nulls -- and contributes only its suffix,
    and only if the validator accepts it. The original name is display metadata.
    """
    suffix = declared_suffix(filename)
    return document_id(data) + (suffix if suffix in ACCEPTED_SUFFIXES else "")


def _document_context(doc_id: str) -> bytes:
    return f"document/{doc_id}".encode("ascii")


def store(data: bytes, filename: str) -> Path:
    """Seal the document under DOCUMENT_DIR and return its path.

    Sealed before anything is written, so a missing key raises KeyUnavailable
    with nothing on disk. Written to a temporary and moved into place, like
    the index and the manifest.
    """
    sealed = at_rest.seal(data, _document_context(document_id(data)))
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(DOCUMENT_DIR, 0o700)
    path = DOCUMENT_DIR / storage_name(data, filename)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(sealed)
    os.chmod(temp, 0o600)
    os.replace(temp, path)
    return path


def read_stored(doc_id: str) -> bytes | None:
    """The stored document's original bytes, or None if none is on disk.

    Raises at_rest.Tampered when the file does not open under its own id --
    edited, renamed onto another id, or never sealed -- and KeyUnavailable when
    there is no key. Callers still compare the hash with verify(), which is
    what tells "changed and resealed by someone holding the key" apart.
    """
    path = stored_path(doc_id)
    if path is None:
        return None
    return at_rest.unseal(path.read_bytes(), _document_context(doc_id))


def stored_path(doc_id: str) -> Path | None:
    """The stored document for this id, or None if its bytes are not on disk.

    Matched by prefix, since the stored name is the digest plus a suffix the id
    does not carry. An empty id returns None rather than an arbitrary match.
    """
    if not doc_id:
        return None
    found = (
        sorted(p for p in DOCUMENT_DIR.glob(doc_id + "*") if not p.name.endswith(".tmp"))
        if DOCUMENT_DIR.is_dir()
        else []
    )
    return found[0] if found else None


def _signed_payload(known: dict) -> bytes:
    """The canonical bytes the signature covers: version and entries."""
    return json.dumps(
        {"format_version": FORMAT_VERSION, "entries": known},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def entries() -> dict:
    """Every manifest entry, keyed by document id, after checking the signature.

    A corrupt manifest raises rather than returning {}: treating it as empty
    would re-ingest everything and overwrite the records that detect tampering.
    An unsigned (format 1) or wrongly signed one raises too, for the same
    reason: its hashes are only worth anything if nobody without the key wrote
    them.
    """
    if not MANIFEST_PATH.exists():
        return {}
    stored = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(stored, dict) or stored.get("format_version") != FORMAT_VERSION:
        raise LegacyManifest()
    known = stored.get("entries")
    if not isinstance(known, dict) or not at_rest.check_signature(
        _signed_payload(known), stored.get("mac")
    ):
        raise ManifestTampered()
    return known


def lookup(doc_id: str) -> dict | None:
    """The manifest entry, or None if this document is not known.

    This is what makes re-ingest ALREADY_INDEXED instead of a duplicate. Note
    the asymmetry: the same bytes under a different filename are the same
    document, while the same filename with different bytes is a new one.
    """
    return entries().get(doc_id)


def _write_manifest(known: dict) -> None:
    """The only writer for MANIFEST_PATH. Atomic, owner-only.

    Written to a temp file and moved into place so a crash mid-write cannot
    leave a half-written manifest, which entries() would refuse to parse and
    which no longer detects tampering. Signed before anything is written, so a
    missing key leaves the previous manifest in place.
    """
    signed = {
        "format_version": FORMAT_VERSION,
        "entries": known,
        "mac": at_rest.sign(_signed_payload(known)),
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(MANIFEST_DIR, 0o700)
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(signed, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, MANIFEST_PATH)


def record(doc_id: str, document_name: str, page_count: int, chunk_count: int) -> None:
    """Add or update this document's entry. Metadata only, never chunk text."""
    known = entries()
    known[doc_id] = {
        "document_name": document_name,
        "page_count": page_count,
        "chunk_count": chunk_count,
        "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write_manifest(known)


def delete(doc_id: str) -> tuple[bool, Path | None]:
    """Forget a document: remove its stored bytes and its manifest entry.

    Returns (entry_removed, path_of_removed_file). An orphan -- bytes with no
    entry, or the reverse -- removes the half that exists, so this doubles as
    drift repair.

    The file is unlinked before the entry is dropped, so if this dies halfway
    the surviving state is the detectable one: verify reports an entry whose
    file is missing, while bytes with no entry are an orphan nothing audits.

    A PermissionError here means the artifacts belong to another user, in
    practice from one run under sudo. Left to the caller to explain.
    """
    path = stored_path(doc_id)
    if path is not None:
        path.unlink()

    known = entries()
    existed = known.pop(doc_id, None) is not None
    if existed:
        _write_manifest(known)
    return existed, path


def verify(doc_id: str, data: bytes) -> bool:
    """True when `data` still hashes to its recorded digest.

    Called by pipeline.verify() -- which `ingest.cli --verify` and the agents'
    startup check both run -- and before reindex_pending() re-ingests a stored
    copy. A mismatch means the document changed since ingest: surface it and do
    not serve the affected material.
    """
    return doc_id in entries() and document_id(data) == doc_id
