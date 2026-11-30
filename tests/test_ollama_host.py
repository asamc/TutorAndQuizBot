"""OLLAMA_HOST must point at this machine. See security/ollama_host.py.

Every chat prompt carries retrieved document text, so a remote OLLAMA_HOST would
send course material off the machine with no error. These pin which values are
accepted and that the URL handed to ollama is the one that was checked.
"""

import pytest

from security import ollama_host
from security.ollama_host import (
    DEFAULT_URL,
    MESSAGE_HOST_REFUSED,
    OllamaHostRefused,
    loopback_url,
    ollama_client,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, DEFAULT_URL),
        ("", DEFAULT_URL),
        ("   ", DEFAULT_URL),
        ("127.0.0.1", "http://127.0.0.1:11434"),
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("localhost:8080", "http://localhost:8080"),
        ("LOCALHOST", "http://localhost:11434"),
        ("http://127.0.0.5:1", "http://127.0.0.5:1"),
        ("[::1]:11434", "http://[::1]:11434"),
        ("http://[::1]", "http://[::1]:11434"),
        ("https://localhost", "https://localhost:11434"),
        ("http://localhost:11434/prefix/", "http://localhost:11434/prefix"),
    ],
)
def test_loopback_values_are_accepted_and_rebuilt(raw, expected):
    assert loopback_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "0.0.0.0",
        "0.0.0.0:11434",
        "192.168.1.5",
        "10.0.0.1:11434",
        "http://[2001:db8::1]:11434",
        "example.com",
        # Names are refused rather than resolved: they can resolve anywhere.
        "localhost.example.com",
        "ollama.internal:11434",
        # The real destination is after the '@'.
        "http://127.0.0.1@evil.example",
        "user:pw@localhost",
        "ftp://127.0.0.1",
        "file:///etc/passwd",
        "127.0.0.1:99999",
        "127.0.0.1:port",
        "http://localhost:11434/?next=evil.example",
        "http://",
        "::",
    ],
)
def test_anything_else_is_refused(raw):
    with pytest.raises(OllamaHostRefused):
        loopback_url(raw)


def test_the_refusal_never_echoes_the_configured_value():
    with pytest.raises(OllamaHostRefused) as excinfo:
        loopback_url("secret-host.example:11434")
    assert str(excinfo.value) == MESSAGE_HOST_REFUSED
    assert "secret-host" not in str(excinfo.value)


def test_the_client_gets_the_checked_url_and_reads_the_env_each_call(monkeypatch):
    import ollama

    hosts = []
    monkeypatch.setattr(ollama, "Client", lambda host: hosts.append(host) or object())
    ollama_host._client_for.cache_clear()

    monkeypatch.setenv("OLLAMA_HOST", "localhost:9999")
    ollama_client()
    monkeypatch.setenv("OLLAMA_HOST", "10.0.0.1")
    with pytest.raises(OllamaHostRefused):
        ollama_client()

    assert hosts == ["http://localhost:9999"]
    ollama_host._client_for.cache_clear()
