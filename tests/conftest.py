"""Shared fixtures.

Every test gets a fresh in-memory master key, so the suite never reads or writes
the real OS keychain and CI runners need none. The application itself has no
such fallback: security/at_rest.py refuses when the keychain is unavailable.
"""

import pytest

from security import at_rest


@pytest.fixture(autouse=True)
def in_memory_key():
    provider = at_rest.StaticKeyProvider()
    previous = at_rest.set_key_provider(provider)
    yield provider
    at_rest.set_key_provider(previous)
