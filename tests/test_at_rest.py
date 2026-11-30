"""security/at_rest.py: sealing, signing, and where the key comes from.

The keychain tests replace the keyring module with a fake, so nothing here
touches the real OS keychain.
"""

import base64

import pytest

from security import at_rest
from security.at_rest import (
    MESSAGE_KEY_UNAVAILABLE,
    MESSAGE_TAMPERED,
    KeychainKeyProvider,
    KeyUnavailable,
    StaticKeyProvider,
    Tampered,
    check_signature,
    is_sealed,
    seal,
    set_key_provider,
    sign,
    unseal,
)

PLAINTEXT = b"Integrity means data has not been modified in transit."


# ---------------------------------------------------------------------------
# Sealing
# ---------------------------------------------------------------------------


def test_round_trip():
    assert unseal(seal(PLAINTEXT, b"document/abc"), b"document/abc") == PLAINTEXT


def test_the_sealed_blob_does_not_contain_the_plaintext():
    blob = seal(PLAINTEXT, b"ctx")
    assert is_sealed(blob)
    assert b"Integrity" not in blob


def test_every_seal_uses_a_fresh_nonce():
    assert seal(PLAINTEXT, b"ctx") != seal(PLAINTEXT, b"ctx")


def test_a_blob_opened_under_another_context_is_refused():
    """What makes moving one file into another file's place fail."""
    blob = seal(PLAINTEXT, b"document/aaa")
    with pytest.raises(Tampered):
        unseal(blob, b"document/bbb")


@pytest.mark.parametrize("position", [0, 4, 10, 20, -1])
def test_one_flipped_bit_anywhere_is_refused(position):
    blob = bytearray(seal(PLAINTEXT, b"ctx"))
    blob[position] ^= 0x01
    with pytest.raises(Tampered):
        unseal(bytes(blob), b"ctx")


@pytest.mark.parametrize("blob", [b"", b"TQB1", b"TQB1" + b"\x00" * 20, PLAINTEXT])
def test_short_or_unsealed_input_is_refused(blob):
    with pytest.raises(Tampered):
        unseal(blob, b"ctx")


def test_a_different_key_cannot_open_the_blob():
    blob = seal(PLAINTEXT, b"ctx")
    set_key_provider(StaticKeyProvider())
    with pytest.raises(Tampered):
        unseal(blob, b"ctx")


def test_a_refusal_carries_only_our_message_and_no_chain():
    with pytest.raises(Tampered) as excinfo:
        unseal(seal(PLAINTEXT, b"a"), b"b")
    assert str(excinfo.value) == MESSAGE_TAMPERED
    assert excinfo.value.__context__ is None
    assert excinfo.value.__cause__ is None


# ---------------------------------------------------------------------------
# Signing
# ---------------------------------------------------------------------------


def test_a_signature_checks_out():
    assert check_signature(b"entries", sign(b"entries"))


def test_a_changed_message_fails_the_signature():
    assert not check_signature(b"entries!", sign(b"entries"))


@pytest.mark.parametrize("tag", [None, 0, b"bytes", "", "00" * 32])
def test_a_missing_or_malformed_tag_fails(tag):
    assert not check_signature(b"entries", tag)


def test_a_signature_from_another_key_fails():
    tag = sign(b"entries")
    set_key_provider(StaticKeyProvider())
    assert not check_signature(b"entries", tag)


def test_the_signing_key_is_not_the_encryption_key():
    """Derived separately, so no key does two jobs."""
    assert at_rest._derived(at_rest._SIGNING_INFO) != at_rest._derived(
        at_rest._ENCRYPTION_INFO
    )


# ---------------------------------------------------------------------------
# The keychain provider
# ---------------------------------------------------------------------------


class FakeKeyring:
    def __init__(self, stored=None, fail=None, drop_writes=False):
        self.stored = dict(stored or {})
        self.fail = fail
        self.drop_writes = drop_writes
        self.writes = 0

    def get_password(self, service, item):
        if self.fail is not None:
            raise self.fail
        return self.stored.get((service, item))

    def set_password(self, service, item, value):
        if self.fail is not None:
            raise self.fail
        self.writes += 1
        if not self.drop_writes:
            self.stored[(service, item)] = value


@pytest.fixture
def fake_keyring(monkeypatch):
    def install(**kwargs):
        fake = FakeKeyring(**kwargs)
        monkeypatch.setattr(at_rest, "_keyring", lambda: fake)
        return fake

    return install


def test_first_use_creates_and_stores_a_key(fake_keyring):
    fake = fake_keyring()
    key = KeychainKeyProvider().master_key()
    assert len(key) == 32
    assert fake.writes == 1
    stored = fake.stored[(at_rest.KEYCHAIN_SERVICE, at_rest.KEYCHAIN_ITEM)]
    assert base64.b64decode(stored) == key


def test_later_use_reads_the_stored_key_without_writing(fake_keyring):
    existing = b"k" * 32
    fake = fake_keyring(
        stored={
            (at_rest.KEYCHAIN_SERVICE, at_rest.KEYCHAIN_ITEM): base64.b64encode(
                existing
            ).decode()
        }
    )
    assert KeychainKeyProvider().master_key() == existing
    assert fake.writes == 0


def test_no_keychain_refuses_and_writes_no_key_file(fake_keyring, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_keyring(fail=RuntimeError("No recommended backend; secret at /home/x"))
    with pytest.raises(KeyUnavailable) as excinfo:
        KeychainKeyProvider().master_key()
    assert str(excinfo.value) == MESSAGE_KEY_UNAVAILABLE
    assert excinfo.value.__context__ is None
    assert list(tmp_path.iterdir()) == [], "no fallback key file may be written"


def test_a_backend_that_silently_drops_the_write_is_refused(fake_keyring):
    """Otherwise the key would vanish with the process, and every file with it."""
    fake_keyring(drop_writes=True)
    with pytest.raises(KeyUnavailable):
        KeychainKeyProvider().master_key()


@pytest.mark.parametrize("stored", ["not base64!", base64.b64encode(b"short").decode()])
def test_a_malformed_stored_key_is_refused_and_never_replaced(fake_keyring, stored):
    fake = fake_keyring(stored={(at_rest.KEYCHAIN_SERVICE, at_rest.KEYCHAIN_ITEM): stored})
    with pytest.raises(KeyUnavailable):
        KeychainKeyProvider().master_key()
    assert fake.writes == 0, "overwriting a key would orphan every sealed file"


def test_the_key_is_read_once_per_process(fake_keyring):
    fake = fake_keyring()
    provider = KeychainKeyProvider()
    provider.master_key()
    fake.fail = RuntimeError("locked")
    provider.master_key()  # cached, so the now-failing backend is not asked


def test_sealing_with_no_key_refuses_rather_than_writing_plaintext(monkeypatch):
    class Unavailable:
        def master_key(self):
            raise KeyUnavailable()

    set_key_provider(Unavailable())
    with pytest.raises(KeyUnavailable):
        seal(PLAINTEXT, b"ctx")
