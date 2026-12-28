"""Shared helpers for the health-import plug-in tests: load `main.py` by path (the plug-in folder is not a package),
and generators for SYNTHETIC exports (never real health data): Apple Health `export.xml` look-alikes and CSV files."""

from __future__ import annotations

import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import personal_assistant.plugins as plugins_pkg

HEALTH_DIR = Path(plugins_pkg.__file__).parent / "examples" / "health_import"
CANARY = "CANARY-9f3b2c"
TODAY = date(2026, 12, 22)


def load_health() -> ModuleType:
    spec = importlib.util.spec_from_file_location("health_main_under_test", HEALTH_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["health_main_under_test"] = mod
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # a __pycache__ in the source folder would make the plug-in untrustable
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def write_data(folder: Path, files: dict[str, bytes | str], toml: str | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    if toml is not None:
        (folder / "health.toml").write_text(toml, encoding="utf-8")
    return folder


def analyze_folder(folder: Path) -> Any:
    m = load_health()
    return m.analyze(m.load_config(folder))


# --------------------------------------------------------------------------- Apple Health look-alike
DOCTYPE = """<!DOCTYPE HealthData [
<!-- HealthKit Export Version: 14 -->
<!ELEMENT HealthData (ExportDate,Me,(Record|Correlation|Workout|ActivitySummary)*)>
<!ATTLIST HealthData
  locale CDATA #REQUIRED
>
<!ELEMENT ExportDate EMPTY>
<!ATTLIST ExportDate
  value CDATA #REQUIRED
>
<!ELEMENT Me EMPTY>
<!ELEMENT Record ((MetadataEntry|HeartRateVariabilityMetadataList)*)>
<!ATTLIST Record
  type          CDATA #REQUIRED
  unit          CDATA #IMPLIED
  value         CDATA #IMPLIED
  sourceName    CDATA #REQUIRED
  sourceVersion CDATA #IMPLIED
  device        CDATA #IMPLIED
  creationDate  CDATA #IMPLIED
  startDate     CDATA #REQUIRED
  endDate       CDATA #REQUIRED
>
]>
"""


def ts(d: date, hh: int = 0, mm: int = 0, off: str = "-0800") -> str:
    return f"{d.isoformat()} {hh:02d}:{mm:02d}:00 {off}"


def rec(
    typ: str,
    start: str,
    end: str,
    value: str,
    unit: str | None = None,
    source: str = "Phone",
    device: str = "&lt;&lt;HKDevice: name:iPhone, model:iPhone&gt;&gt;",
    meta: str = "",
) -> str:
    u = f' unit="{unit}"' if unit else ""
    inner = f'\n  <MetadataEntry key="HKNote" value="{meta}"/>\n ' if meta else ""
    tail = f">{inner}</Record>" if inner else "/>"
    return (
        f' <Record type="{typ}" sourceName="{source}" sourceVersion="17.1" device="{device}"{u} '
        f'creationDate="{end}" startDate="{start}" endDate="{end}" value="{value}"{tail}'
    )


def workout(
    kind: str, start: str, end: str, minutes: str, source: str = "Watch", unit: str = "min", note: str = ""
) -> str:
    return (
        f' <Workout workoutActivityType="{kind}" duration="{minutes}" durationUnit="{unit}" '
        f'sourceName="{source}" sourceVersion="10.1" device="&lt;&lt;HKDevice: name:Watch&gt;&gt;" '
        f'creationDate="{end}" startDate="{start}" endDate="{end}">\n'
        f'  <MetadataEntry key="HKIndoorWorkout" value="0"/>\n'
        f'  <MetadataEntry key="note" value="{note}"/>\n'
        f'  <WorkoutEvent type="HKWorkoutEventTypePause" date="{start}"/>\n'
        f'  <WorkoutStatistics type="HKQuantityTypeIdentifierHeartRate" average="120" unit="count/min"/>\n'
        f" </Workout>"
    )


def apple(
    records: list[str], workouts: list[str] | None = None, *, doctype: str = DOCTYPE, me: str = ""
) -> bytes:
    head = (
        '<?xml version="1.0" encoding="UTF-8"?>\n' + doctype + '<HealthData locale="en_US">\n'
        ' <ExportDate value="2026-12-22 08:00:00 -0800"/>\n'
        f' <Me HKCharacteristicTypeIdentifierDateOfBirth="1900-01-01" HKCharacteristicTypeIdentifierBiologicalSex="{me}"/>\n'
    )
    return (head + "\n".join(records + (workouts or [])) + "\n</HealthData>\n").encode("utf-8")


SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
STEPS = "HKQuantityTypeIdentifierStepCount"
RHR = "HKQuantityTypeIdentifierRestingHeartRate"
MASS = "HKQuantityTypeIdentifierBodyMass"
ASLEEP = {
    "core": "HKCategoryValueSleepAnalysisAsleepCore",
    "deep": "HKCategoryValueSleepAnalysisAsleepDeep",
    "rem": "HKCategoryValueSleepAnalysisAsleepREM",
    "unspec": "HKCategoryValueSleepAnalysisAsleepUnspecified",
    "legacy": "HKCategoryValueSleepAnalysisAsleep",
}
INBED = "HKCategoryValueSleepAnalysisInBed"
AWAKE = "HKCategoryValueSleepAnalysisAwake"


def minutes_to_hm(total: int) -> tuple[int, int]:
    return divmod(total, 60)


def night_records(
    wake: date, asleep_min: int, off: str = "-0800", source: str = "Phone", dup: bool = True
) -> list[str]:
    """One night ending on `wake`: asleep `asleep_min` minutes starting 23:30 the evening before, as Core/Deep/REM
    stages, plus an InBed segment, an Awake blip, and (dup) a second source's overlapping Unspecified segment."""
    prev = wake - timedelta(days=1)
    s0 = 23 * 60 + 30  # minutes after midnight of `prev`
    cuts = [0, asleep_min // 2, asleep_min * 3 // 4, asleep_min]
    kinds = ["core", "deep", "rem"]

    def at(offset_min: int) -> str:
        t = s0 + offset_min
        day = prev + timedelta(days=t // 1440)
        h, m = minutes_to_hm(t % 1440)
        return ts(day, h, m, off)

    out = [rec(SLEEP, at(-30), at(asleep_min + 20), INBED, source=source)]
    for k, a, b in zip(kinds, cuts[:-1], cuts[1:], strict=True):
        out.append(rec(SLEEP, at(a), at(b), ASLEEP[k], source=source))
    out.append(rec(SLEEP, at(60), at(75), AWAKE, source=source))
    if dup:
        out.append(rec(SLEEP, at(0), at(asleep_min), ASLEEP["unspec"], source="Watch"))
    return out


def day_ts(d: date, hh: int, mm: int, off: str = "-0800") -> str:
    return ts(d, hh, mm, off)


# --------------------------------------------------------------------------- CSV
def csv_text(
    rows: list[tuple[str, str, str, str]], header: str = "Date,Metric,Value,Unit", delim: str = ","
) -> str:
    lines = [header.replace(",", delim)]
    for r in rows:
        lines.append(delim.join(_q(c, delim) for c in r))
    return "\n".join(lines) + "\n"


def _q(cell: str, delim: str) -> str:
    return '"' + cell.replace('"', '""') + '"' if delim in cell or '"' in cell or "\n" in cell else cell


# three nights/days (HAND-VALUES): sleep 7.5, 6.0, 5.5 h ; steps 9000, 4000, 12000 ; resting 58, 60, 56 ; weight 70.0 kg
BASE_DAYS = [date(2026, 12, 19), date(2026, 12, 20), date(2026, 12, 21)]
BASE_SLEEP = [7.5, 6.0, 5.5]
BASE_STEPS = [9000.0, 4000.0, 12000.0]
BASE_RHR = [58.0, 60.0, 56.0]


def base_rows(datefmt: str = "%Y-%m-%d") -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    for d, s, st, r in zip(BASE_DAYS, BASE_SLEEP, BASE_STEPS, BASE_RHR, strict=True):
        ds = d.strftime(datefmt)
        rows += [
            (ds, "sleep", f"{s}", "h"),
            (ds, "steps", f"{int(st)}", "count"),
            (ds, "resting_heart_rate", f"{int(r)}", "bpm"),
        ]
    rows.append((BASE_DAYS[2].strftime(datefmt), "weight", "70.0", "kg"))
    return rows
