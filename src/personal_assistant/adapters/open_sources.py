"""Key-free fallback sources behind the web search pipeline (agent/websearch.py), each named in the answer.

- Wikipedia (en.wikipedia.org REST: /w/rest.php/v1/search/page, then /api/rest_v1/page/summary/<title>) for facts.
- Open-Meteo (geocoding-api.open-meteo.com + api.open-meteo.com/v1/forecast) for weather: no key, free.

Only fixed hosts are contacted (no URL from a result or a page is ever followed here), redirects are not followed, every
request has a timeout and a size cap, no proxy from the environment and no cookies. What leaves the machine: the same
search words SearXNG gets (Wikipedia), or a place name (Open-Meteo), then coordinates for the forecast.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.web_search import WebResult
from personal_assistant.tls import shared_ssl_context

TIMEOUT_S = 5.0
MAX_BODY = 500_000
UA = "JarvisLocalAssistant/1.0 (personal desktop assistant; low volume)"
CONTACT_ENV = "PA_WEB_CONTACT"
_CONTACT_OK = re.compile(r"(?:https?://|mailto:)?[\w.@:/+-]{3,120}")


def wiki_contact() -> str | None:
    """Wikimedia's User-Agent policy wants contact details (a URL or an email) and answers 403 without them. Jarvis never
    invents them: the user sets PA_WEB_CONTACT (any page or address they are happy to send to Wikimedia). Unset:
    Wikipedia is skipped, with no request made."""
    c = os.environ.get(CONTACT_ENV, "").strip()
    return c if _CONTACT_OK.fullmatch(c) else None


WIKI = "https://en.wikipedia.org"
GEO = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
_TAG = re.compile(r"<[^<>]{0,200}>")


async def _get_json(
    url: str,
    params: dict[str, Any],
    transport: httpx.AsyncBaseTransport | None,
    headers: dict[str, str] | None = None,
) -> Any:
    async def run() -> Any:
        async with httpx.AsyncClient(
            transport=transport,
            verify=shared_ssl_context(),
            trust_env=False,
            follow_redirects=False,
            timeout=TIMEOUT_S,
            headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})},
        ) as c:
            async with c.stream("GET", url, params=params) as r:
                if r.status_code != 200:
                    raise SourceUnavailable(f"http {r.status_code}")
                body = bytearray()
                async for chunk in r.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_BODY:
                        raise SourceUnavailable("answer too large")
        return json.loads(bytes(body))

    try:
        return await asyncio.wait_for(run(), TIMEOUT_S)
    except SourceUnavailable:
        raise
    except (TimeoutError, httpx.HTTPError, OSError, ValueError) as exc:
        raise SourceUnavailable(type(exc).__name__) from exc


async def _get_json_retry(
    url: str, params: dict[str, Any], transport: httpx.AsyncBaseTransport | None
) -> Any:
    """One retry after a timeout or a transport error (never after an HTTP answer such as 429). Live the
    first Open-Meteo request after an idle spell timed out at 5 s and the next one took 1.7 s."""
    try:
        return await _get_json(url, params, transport)
    except SourceUnavailable as exc:
        if str(exc).startswith(("http ", "answer too large")):
            raise
    return await _get_json(url, params, transport)


def _clean(s: Any, n: int) -> str:
    return " ".join(_TAG.sub("", str(s or "")).split())[:n]


async def wikipedia(
    query: str, *, limit: int = 2, transport: httpx.AsyncBaseTransport | None = None
) -> list[WebResult]:
    """The lead paragraphs of the top Wikipedia articles for the query (English). Raises SourceUnavailable."""
    contact = wiki_contact()
    if contact is None:
        raise SourceUnavailable(f"Wikipedia needs {CONTACT_ENV} (contact for its User-Agent policy)")
    ua = {"User-Agent": f"{UA[:-1]}; {contact})"}
    data = await _get_json(f"{WIKI}/w/rest.php/v1/search/page", {"q": query[:200], "limit": 3}, transport, ua)
    pages = [p for p in (data.get("pages") or []) if isinstance(p, dict) and p.get("key")][:limit]
    out: list[WebResult] = []
    for p in pages:
        key = str(p["key"])[:200]
        try:
            s = await _get_json(f"{WIKI}/api/rest_v1/page/summary/{quote(key, safe='')}", {}, transport, ua)
        except SourceUnavailable:
            continue
        if not isinstance(s, dict) or s.get("type") == "disambiguation":
            continue
        extract = _clean(s.get("extract"), 900)
        if not extract:
            continue
        stamp = str(s.get("timestamp") or "")
        out.append(
            WebResult(
                title=_clean(s.get("title") or p.get("title"), 200),
                url=f"{WIKI}/wiki/{quote(key, safe='')}",
                snippet=(f"{_clean(s.get('description'), 120)}. " if s.get("description") else "") + extract,
                domain="en.wikipedia.org",
                published=stamp[:10] if len(stamp) >= 10 and stamp[4] == "-" else None,
                source="wikipedia",
                date_kind="last edited",  # the summary's timestamp is the latest edit, not a publication date
            )
        )
    return out


# ------------------------------------------------------------------------------------------------ weather
_WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers", 82: "heavy showers",
    85: "snow showers", 86: "heavy snow showers", 95: "thunderstorms", 96: "thunderstorms with hail",
    99: "thunderstorms with hail",
}  # fmt: skip
_PLACE_LEAD = re.compile(
    r"^(?:the )?(?:weather|forecast|temperature)(?: forecast)?(?: like)? (?:in|at|for|of) ", re.IGNORECASE
)
_PLACE_TAIL = re.compile(
    r" (?:today|tonight|tomorrow|right now|now|later today|this week|this weekend|this morning|this afternoon|"
    r"this evening|tomorrow morning|tomorrow afternoon|tomorrow evening|tomorrow night|outside|aaj|kal|abhi)$",
    re.IGNORECASE,
)
_W_WORD = r"(?:weather|forecast|temperature|mausam)"
_HI_PLACE_Q = re.compile(
    rf"^(?P<p>[^\W\d_]{{2,30}}(?: [^\W\d_]{{2,30}}){{0,2}}?) (?:ka|ki|ke|mein|me) {_W_WORD}\b", re.IGNORECASE
)
_PLACE_THEN_WORD = re.compile(rf"^(?P<p>[^\W\d_][^,]{{0,60}}?) {_W_WORD}$", re.IGNORECASE)
_WORD_THEN_PLACE = re.compile(rf"^(?:the )?{_W_WORD}(?: (?P<p>.{{1,60}}))?$", re.IGNORECASE)
# Older names the geocoder (GeoNames) does not know as the city's name.
_OLD_NAMES = {
    "bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata", "gurgaon": "Gurugram",
    "poona": "Pune", "trivandrum": "Thiruvananthapuram", "mysore": "Mysuru", "baroda": "Vadodara",
    "benares": "Varanasi", "banaras": "Varanasi", "cochin": "Kochi", "mangalore": "Mangaluru",
    "pondicherry": "Puducherry", "dilli": "Delhi", "new delhi": "New Delhi", "simla": "Shimla", "calicut": "Kozhikode",
}  # fmt: skip
TOMORROW = re.compile(r"\b(?:tomorrow|kal)\b", re.IGNORECASE)


def _untimed(q: str) -> str:
    for _ in range(2):
        q = _PLACE_TAIL.sub("", q)
    return q


def place_of(query: str) -> str:
    """'weather in Pune today' -> 'Pune'; 'forecast for New York, US tomorrow' -> 'New York'; 'pune weather' -> 'pune';
    'Delhi ka mausam' -> 'Delhi'; 'weather today' -> '' (no place named: the caller uses the user's home city)."""
    q = " ".join(query.split()).strip(" ?.!")
    m = _HI_PLACE_Q.match(q)
    if m:
        return m.group("p")[:60]
    led = _PLACE_LEAD.sub("", q, count=1)
    if led == q:
        q = _untimed(q)
        m = _PLACE_THEN_WORD.match(q) or _WORD_THEN_PLACE.match(q)
        if m:
            led = m.group("p") or ""
    return _untimed(led).split(",", 1)[0].strip()[:60]


@dataclass(frozen=True)
class Weather:
    place: str
    now_c: float | None
    now_text: str
    wind_kmh: float | None
    days: list[tuple[str, float, float, int | None, str]]  # (date, min, max, rain %, text)


async def weather(place: str, *, transport: httpx.AsyncBaseTransport | None = None) -> Weather | None:
    """None when the place is unknown. Raises SourceUnavailable."""
    if len(place) < 2:
        return None
    place = _OLD_NAMES.get(place.lower(), place)
    geo = await _get_json_retry(
        GEO, {"name": place, "count": 5, "language": "en", "format": "json"}, transport
    )
    hits = [h for h in (geo.get("results") or []) if isinstance(h, dict)] if isinstance(geo, dict) else []
    if not hits:
        return None
    # an exact name first, then the most populous: "Bangalore" alone matched only "Bangalore Town", Sindh
    h = max(
        hits, key=lambda x: (str(x.get("name", "")).lower() == place.lower(), int(x.get("population") or 0))
    )
    lat, lon = float(h["latitude"]), float(h["longitude"])
    f = await _get_json_retry(
        FORECAST,
        {
            "latitude": round(lat, 3),
            "longitude": round(lon, 3),
            "current": "temperature_2m,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            "timezone": "auto",
            "forecast_days": 2,
        },
        transport,
    )
    cur, d = f.get("current") or {}, f.get("daily") or {}
    days = []
    for i, day in enumerate(d.get("time") or []):
        rain = (d.get("precipitation_probability_max") or [None] * 2)[i]
        days.append(
            (
                str(day),
                float(d["temperature_2m_min"][i]),
                float(d["temperature_2m_max"][i]),
                None if rain is None else int(rain),
                _WMO.get(int(d["weather_code"][i]), "mixed weather"),
            )
        )
    name = ", ".join(str(x) for x in (h.get("name"), h.get("admin1"), h.get("country")) if x)
    return Weather(
        place=_clean(name, 120),
        now_c=None if cur.get("temperature_2m") is None else float(cur["temperature_2m"]),
        now_text=_WMO.get(int(cur.get("weather_code", -1)), ""),
        wind_kmh=None if cur.get("wind_speed_10m") is None else float(cur["wind_speed_10m"]),
        days=days,
    )


def weather_text(w: Weather, *, tomorrow: bool) -> str:
    """A short answer built from the numbers alone (no model): every figure is Open-Meteo's."""

    def day(label: str, row: tuple[str, float, float, int | None, str]) -> str:
        _d, lo, hi, rain, text = row
        r = f", {rain}% chance of rain" if rain is not None else ""
        return f"{label} {text}, {round(lo)} to {round(hi)}°C{r}."

    parts = [f"{w.place}:"]
    if not tomorrow and w.now_c is not None:
        parts.append(f"{round(w.now_c)}°C now" + (f" and {w.now_text}." if w.now_text else "."))
    if tomorrow and len(w.days) > 1:
        parts.append(day("Tomorrow", w.days[1]))
    elif w.days:
        parts.append(day("Today", w.days[0]))
    return " ".join(parts) + " [1]"


class OpenSources:
    """What agent/websearch uses besides SearXNG: Wikipedia, Open-Meteo and the SSRF-safe page fetch. Tests pass fakes
    (transports and a resolver); nothing here is a model tool."""

    def __init__(
        self,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        fetch_transport: httpx.AsyncBaseTransport | None = None,
        resolve: Any = None,
    ) -> None:
        self.transport, self.fetch_transport, self.resolve = transport, fetch_transport, resolve

    async def wikipedia(self, query: str) -> list[WebResult]:
        return await wikipedia(query, transport=self.transport)

    async def weather(self, place: str) -> Weather | None:
        return await weather(place, transport=self.transport)

    async def page(self, url: str) -> str:
        from personal_assistant.security import safe_fetch

        return await safe_fetch.fetch_text(url, resolve=self.resolve, transport=self.fetch_transport)

    async def page_html(self, url: str) -> str:
        """The page's HTML for passage reading; robots.txt is asked first (security/safe_fetch.fetch_page)."""
        from personal_assistant.security import safe_fetch

        return await safe_fetch.fetch_page(url, resolve=self.resolve, transport=self.fetch_transport)
