"""Keep every Ollama request on this machine.

Every prompt sent to the chat model carries retrieved document text, and every
embed call carries a whole chunk. The ollama library reads OLLAMA_HOST to decide
where those go, so one environment variable pointed at another machine would
send the course material off the box with no error anywhere. This module is the
one place that address is decided:

- **Loopback or nothing.** Only `localhost` and literal loopback IPs
  (127.0.0.0/8, ::1) are accepted. Any other hostname is refused rather than
  resolved, because a name can resolve anywhere.
- **The checked address is the used address.** The URL is rebuilt from the
  parsed parts and handed to ollama.Client explicitly, so there is no second
  parser (ollama's own) that could read the same string differently. A value
  like `127.0.0.1@evil.com` has hostname `evil.com` here and is refused.
- **Read per call.** ollama's module-level functions use a client built from
  the environment at import time; ollama_client() reads it each time.

What this does not cover: the address the Ollama *server* listens on. A server
bound to 0.0.0.0 exposes the model to the network without sending our documents
anywhere, and this process cannot see that setting. SETUP.md section 4 checks
it by hand.
"""

from __future__ import annotations

import functools
import ipaddress
import os
from urllib.parse import urlsplit

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_PORT = 11434

# Fixed, and never echoes the configured value: it is shown in the UI.
MESSAGE_HOST_REFUSED = (
    "OLLAMA_HOST is not a local address this app accepts. Unset it, or set it "
    "to 127.0.0.1 or localhost, so your documents stay on this computer."
)


class OllamaHostRefused(Exception):
    """OLLAMA_HOST is not a loopback address. Carries MESSAGE_HOST_REFUSED."""

    def __init__(self) -> None:
        super().__init__(MESSAGE_HOST_REFUSED)


def loopback_url(raw: str | None) -> str:
    """The Ollama base URL for this OLLAMA_HOST value, or OllamaHostRefused.

    Unset or blank means the default loopback address, as in ollama itself.
    """
    if raw is None or not raw.strip():
        return DEFAULT_URL

    value = raw.strip()
    if "://" not in value:
        value = "http://" + value

    parts = _split(value)
    if parts is None:
        raise OllamaHostRefused()
    scheme, host, port, path = parts

    if scheme not in ("http", "https"):
        raise OllamaHostRefused()
    if not _is_loopback(host):
        raise OllamaHostRefused()

    netloc = f"[{host}]" if ":" in host else host
    return f"{scheme}://{netloc}:{port if port is not None else DEFAULT_PORT}{path}"


def ollama_client():
    """An ollama.Client for the checked OLLAMA_HOST. Raises OllamaHostRefused."""
    return _client_for(loopback_url(os.getenv("OLLAMA_HOST")))


@functools.lru_cache(maxsize=4)
def _client_for(url: str):
    import ollama

    return ollama.Client(host=url)


def _split(value: str) -> tuple[str, str, int | None, str] | None:
    """(scheme, hostname, port, path) or None if the value does not parse cleanly.

    The path is kept, as ollama keeps it: a prefix cannot move the request to
    another machine.

    Credentials are refused outright: they have no use against a local Ollama
    and they are how `host@elsewhere` hides its real destination.
    """
    try:
        parsed = urlsplit(value)
        port = parsed.port  # Raises on a non-numeric or out-of-range port.
    except ValueError:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if not parsed.hostname:
        return None
    if parsed.query or parsed.fragment:
        return None
    return parsed.scheme.lower(), parsed.hostname, port, parsed.path.rstrip("/")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
