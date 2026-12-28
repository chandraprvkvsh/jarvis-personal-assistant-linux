"""Keep one-time login credentials out of the access log: `GET /auth?t=<token>&next=/` is logged by uvicorn with its
query string. Every request target in an access-log record is rewritten:

- on the login path (`/auth`, matched after percent-decoding, case-insensitively, ignoring a trailing `/` or `;params`)
  the WHOLE query string is replaced by REDACTED, whatever its keys;
- elsewhere each `t` / `k` / `q` (search words) parameter (key percent-decoded, repeatedly, and case-folded, so `%74`, `%2574`, `T` all count;
  every repeat of it) gets its value replaced by REDACTED. Other parameters are kept.
"""

from __future__ import annotations

import copy
import logging
import re
from typing import Any
from urllib.parse import unquote_plus

SECRET_KEYS = frozenset({"t", "k", "q"})  # q: the words of a notes search
AUTH_PATH = "/auth"
# redos-8: `([^\s"'?]*)\?([^\s"'#]*)` re-scanned the path from every start (quadratic). Now each '?' is found once and
# its path is read backwards to the previous delimiter or the previous match: the same matches, in linear time.
_QUERY = re.compile(r"\?([^\s\"'#]*)")
_PATH_STOP = frozenset("\"'?")


def _decode(s: str) -> str:
    for _ in range(5):  # double (or deeper) encoding: %2574 -> %74 -> t
        d = unquote_plus(s)
        if d == s:
            break
        s = d
    return s


def _is_auth(path: str) -> bool:
    p = _decode(path).split(";", 1)[0].rstrip("/").lower()
    return p == AUTH_PATH or p.endswith(AUTH_PATH)


def _redact_query(query: str) -> str:
    out: list[str] = []
    for part in re.split(r"([&;])", query):
        key = part.partition("=")[0]
        if part not in ("&", ";") and _decode(key).strip().lower() in SECRET_KEYS:
            out.append(f"{key}=REDACTED")
        else:
            out.append(part)
    return "".join(out)


def _sub(path: str, query: str) -> str:
    return f"{path}?REDACTED" if _is_auth(path) else f"{path}?{_redact_query(query)}"


def redact(text: str) -> str:
    if "?" not in text:
        return text
    out: list[str] = []
    done = 0  # end of the previous match: a path never reaches back into it
    for m in _QUERY.finditer(text):
        start = m.start()
        while start > done and not text[start - 1].isspace() and text[start - 1] not in _PATH_STOP:
            start -= 1
        out += [text[done:start], _sub(text[start : m.start()], m.group(1))]
        done = m.end()
    return "".join(out) + text[done:]


class TokenRedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: redact(v) if isinstance(v, str) else v for k, v in record.args.items()}
        return True


def uvicorn_log_config() -> dict[str, Any]:
    """uvicorn's default logging config with the redaction filter on both handlers: `access`, and `default`, which
    prints `uvicorn.error` records (a WebSocket handshake is logged there with its query string)."""
    from uvicorn.config import LOGGING_CONFIG

    cfg = copy.deepcopy(LOGGING_CONFIG)
    cfg["filters"] = {"redact_token": {"()": f"{__name__}.TokenRedactFilter"}}
    for name in ("access", "default"):
        cfg["handlers"][name]["filters"] = ["redact_token"]
    return cfg
