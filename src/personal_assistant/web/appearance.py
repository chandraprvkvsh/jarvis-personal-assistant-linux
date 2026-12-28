"""Theme and appearance rendering (adapted from momentum services/appearance.py).

The choices live in `AppSettings.appearance` (stored by the settings service). The server writes them onto the
`<html>` element as data attributes and serves the accent colours from `/theme.css`, so the strict CSP
(no inline style or script) holds. Colours are checked with the WCAG 2.x relative-luminance formula: body text
must reach 4.5:1 in every theme, and an accent is used only as a button background (with a computed label)
and as link text (darkened or
lightened until it reaches 4.5:1 on the page and card colours).
"""

from __future__ import annotations

import hashlib
import re

from personal_assistant.contracts.settings import Appearance

MIN_TEXT_CONTRAST = 4.5
MIN_ACCENT_CONTRAST = 3.0  # WCAG non-text contrast: a button or focus ring against the page

THEMES = (
    ("auto", "Follow my system"),
    ("light", "Light"),
    ("dark", "Dark"),
    ("high_contrast", "High contrast"),
)
DENSITIES = (("comfortable", "Comfortable"), ("compact", "Compact"))
TEXT_SIZES = (("small", "Small"), ("medium", "Medium"), ("large", "Large"))

# The page colours of each theme. A test checks that app.css holds exactly these values.
PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#f1f5fb",
        "card": "#ffffff",
        "raised": "#e7eef8",
        "fg": "#0f1a2b",
        "muted": "#47566d",
        "line": "#cdd9ea",
        "ok": "#17663a",
        "warn": "#864f00",
        "bad": "#a1252b",
    },
    "dark": {
        "bg": "#05080f",
        "card": "#0b1424",
        "raised": "#13213a",
        "fg": "#e8f1ff",
        "muted": "#9fb2cf",
        "line": "#1f3452",
        "ok": "#6fdca8",
        "warn": "#ffb454",
        "bad": "#ff9d9d",
    },
    "high_contrast": {
        "bg": "#000000",
        "card": "#000000",
        "raised": "#000000",
        "fg": "#ffffff",
        "muted": "#ffffff",
        "line": "#ffffff",
        "ok": "#7dff9b",
        "warn": "#ffe066",
        "bad": "#ff9a9a",
    },
}

# id: (label, colour on light themes, colour on dark themes). The stored accent is the light colour.
ACCENTS: dict[str, tuple[str, str, str]] = {
    "blue": ("Blue", "#3b6ea5", "#4cc9ff"),
    "green": ("Green", "#2a6f3b", "#7fd197"),
    "purple": ("Purple", "#6a3fa0", "#c3a6f0"),
    "orange": ("Orange", "#a3470a", "#f0a868"),
    "rose": ("Rose", "#a8325a", "#f0a0be"),
    "teal": ("Teal", "#0d6b66", "#6fd3cc"),
}
DEFAULT_ACCENT = ACCENTS["blue"][1]

_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


class FieldError(ValueError):
    """A form problem that names the field it belongs to."""

    def __init__(self, field_name: str, message: str) -> None:
        super().__init__(message)
        self.field = field_name


def parse_hex(value: str) -> str:
    """`#rrggbb` in lower case. Raises ValueError with a plain message for anything else."""
    text = (value or "").strip()
    if text and not text.startswith("#") and re.fullmatch(r"[0-9a-fA-F]{6}", text):
        text = "#" + text
    if not _HEX.match(text):
        raise ValueError("Enter a colour as # followed by six hex digits, for example #3b6ea5.")
    return text.lower()


def _rgb(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def luminance(colour: str) -> float:
    def lin(channel: int) -> float:
        s = channel / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = _rgb(colour)
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast(a: str, b: str) -> float:
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _mix(colour: str, toward: str, amount: float) -> str:
    c, t = _rgb(colour), _rgb(toward)
    return "#" + "".join(f"{round(a + (b - a) * amount):02x}" for a, b in zip(c, t, strict=True))


def accent_roles(accent: str, theme: str) -> dict[str, str]:
    """`accent` (button background), `accent-fg` (its label), `accent-text` (link text) for one theme."""
    pal = PALETTES[theme]
    label = "#ffffff" if contrast(accent, "#ffffff") >= contrast(accent, "#101214") else "#101214"
    text = accent
    for step in range(21):
        text = _mix(accent, pal["fg"], step * 0.05)
        if min(contrast(text, pal["bg"]), contrast(text, pal["card"])) >= MIN_TEXT_CONTRAST:
            break
    return {"accent": accent, "accent-fg": label, "accent-text": text}


def _themes_in_use(theme: str) -> tuple[str, ...]:
    return ("light", "dark") if theme == "auto" else (theme,) if theme in ("light", "dark") else ()


def check_custom_accent(accent: str, theme: str) -> None:
    """Reject a custom accent that would barely show against the page of any theme in use."""
    for name in _themes_in_use(theme):
        ratio = contrast(accent, PALETTES[name]["bg"])
        if ratio < MIN_ACCENT_CONTRAST:
            label = dict(THEMES)[name]
            raise FieldError(
                "custom_accent",
                f"{accent} is too close to the {label} page colour (contrast {ratio:.1f}:1, at least "
                f"{MIN_ACCENT_CONTRAST:g}:1 is needed). Pick a stronger colour.",
            )


def accent_pair(accent: str) -> tuple[str, str]:
    """The (light, dark) colours of a stored accent (a preset has its own dark variant)."""
    for _label, light, dark in ACCENTS.values():
        if accent.lower() == light:
            return light, dark
    return accent, accent


def preset_id(accent: str) -> str:
    for key, (_label, light, _dark) in ACCENTS.items():
        if accent.lower() == light:
            return key
    return "custom"


def build(form: dict[str, str]) -> Appearance:
    """Validate the Appearance form into the settings model. Raises FieldError for a bad value."""
    theme = form.get("theme", "auto")
    if theme not in dict(THEMES):
        raise FieldError("theme", "Choose one of the listed themes.")
    density = form.get("density", "comfortable")
    if density not in dict(DENSITIES):
        raise FieldError("density", "Choose Comfortable or Compact.")
    size = form.get("text_size", "medium")
    if size not in dict(TEXT_SIZES):
        raise FieldError("text_size", "Choose Small, Medium or Large.")
    choice = form.get("accent", "blue")
    if choice == "custom":
        try:
            accent = parse_hex(form.get("custom_accent", ""))
        except ValueError as exc:
            raise FieldError("custom_accent", str(exc)) from exc
        check_custom_accent(accent, theme)
    elif choice in ACCENTS:
        accent = ACCENTS[choice][1]
    else:
        raise FieldError("accent", "Choose one of the listed accent colours.")
    return Appearance(
        theme=theme,
        accent=accent,
        density=density,
        text_size=size,
        reduced_motion=form.get("reduced_motion") == "on",
    )


def _block(selector: str, roles: dict[str, str]) -> str:
    return selector + "{" + "".join(f"--{k}:{v};" for k, v in roles.items()) + "}"


def css_text(a: Appearance) -> str:
    """The per-person accent variables. Built only from validated hex values, never free text."""
    accent = parse_hex(a.accent) if _HEX.match(a.accent or "") else DEFAULT_ACCENT
    light_c, dark_c = accent_pair(accent)
    light, dark = accent_roles(light_c, "light"), accent_roles(dark_c, "dark")
    contrast_roles = accent_roles(dark_c, "high_contrast")
    return (
        "/* Generated from your Appearance settings. */\n"
        + _block(":root", light)
        + "\n"
        + _block(':root[data-theme="light"]', light)
        + "\n"
        + _block(':root[data-theme="dark"]', dark)
        + "\n"
        + _block(':root[data-theme="high_contrast"]', contrast_roles)
        + "\n"
        + "@media (prefers-color-scheme: dark){"
        + _block(':root[data-theme="auto"]', dark)
        + "}\n"
    )


def etag(a: Appearance) -> str:
    return '"' + hashlib.sha256(css_text(a).encode()).hexdigest()[:16] + '"'
