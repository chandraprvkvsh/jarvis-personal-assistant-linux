"""CPU temperature guard: pause always-on wake listening while hot, resume when cooled (hysteresis).

The sensor is the k10temp hwmon (AMD; `coretemp` on Intel), the same reading `thermal-run --temp` prints.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

HWMON = Path("/sys/class/hwmon")
SENSOR_NAMES = ("k10temp", "coretemp", "zenpower")


def read_cpu_temp_c(root: Path | str = HWMON) -> float | None:
    """Degrees C from the first CPU hwmon (temp1_input, or the highest tempN_input), None when unreadable."""
    try:
        dirs = sorted(Path(root).iterdir())
    except OSError:
        return None
    for d in dirs:
        try:
            name = (d / "name").read_text().strip()
        except OSError:
            continue
        if name not in SENSOR_NAMES:
            continue
        vals = []
        for f in sorted(d.glob("temp*_input")):
            try:
                vals.append(int(f.read_text().strip()) / 1000.0)
            except (OSError, ValueError):
                continue
        if vals:
            return max(vals)
    return None


class HeatGuard:
    """paused flips on above `pause_c` (default 92 C: config `heat_pause_c`) and off below `resume_c`; between the two it keeps its state.
    An unreadable sensor never pauses (and never resumes a pause by itself: it keeps the last state)."""

    def __init__(
        self,
        read: Callable[[], float | None] = read_cpu_temp_c,
        pause_c: float = 92.0,
        resume_c: float = 80.0,
    ) -> None:
        self._read, self.pause_c, self.resume_c = read, pause_c, resume_c
        self.paused = False
        self.last_c: float | None = None

    def update(self) -> str | None:
        """Read the sensor; returns "pause" or "resume" when the state just changed, else None."""
        try:
            t = self._read()
        except Exception:
            t = None
        self.last_c = t
        if t is None:
            return None
        if not self.paused and t > self.pause_c:
            self.paused = True
            return "pause"
        if self.paused and t < self.resume_c:
            self.paused = False
            return "resume"
        return None
