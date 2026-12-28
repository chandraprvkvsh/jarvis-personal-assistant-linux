"""One shared, verifying TLS context for the httpx clients the server builds per request.

httpx builds a new `ssl.SSLContext` for every transport and loads the whole CA bundle into it (~0.6 MB of native memory),
even when the URL is plain http://127.0.0.1. Our adapters open a client per request, and a closed httpx client is a
reference cycle: the context was freed only by the cyclic GC, which counts Python objects and never sees that native
memory. Under steady polling (the Console overview every 2 s) the contexts piled up and RSS grew without a plateau.

Verification is unchanged: the same certifi bundle httpx uses by default (or SSL_CERT_FILE / SSL_CERT_DIR when the
caller's client honours the environment, as httpx does with trust_env=True). SSLContext is safe to share between
threads and event loops; nobody may mutate the returned object.
"""

from __future__ import annotations

import ssl
import threading

import httpx

_lock = threading.Lock()
_contexts: dict[bool, ssl.SSLContext] = {}


def shared_ssl_context(*, trust_env: bool = False) -> ssl.SSLContext:
    """The process-wide verifying context; `trust_env` mirrors the httpx client/transport flag it replaces."""
    with _lock:
        ctx = _contexts.get(trust_env)
        if ctx is None:
            ctx = _contexts[trust_env] = httpx.create_ssl_context(verify=True, trust_env=trust_env)
        return ctx


__all__ = ["shared_ssl_context"]
