"""Vocabulary for the wake-phrase collision check: a built-in set of everyday words and near-misses, plus every
lowercase word (2-10 letters) of the system dictionary when there is one (a superset of any 5,000 common words,
so the check is stricter than required)."""

from __future__ import annotations

import re
from pathlib import Path

# Everyday words plus the near-misses of the old default ("hey nova") and of "hey petra"; always checked.
BUILT_IN = (
    "a about after again all also an and any are as at back be because been but by can come could day did do down "
    "even first for from get give go good had has have he her here him his how i if in into is it its just know "
    "like look make man many me more most my new no not now of off on one only or other our out over people "
    "say see she so some take than that the their them then there these they thing think this time to two up us "
    "use very want was way we well what when which who will with would year you your hey hay they pet peter petrol "
    "metro retro extra era hera nova noah now no novo know notes note over petal pedal petty pastry patrol "
    "okay ok linux jarvis assistant computer"
).split()
DICTS = (Path("/usr/share/dict/american-english"), Path("/usr/share/dict/words"))


def vocabulary(dicts: tuple[Path, ...] = DICTS) -> list[str]:
    words = set(BUILT_IN)
    for d in dicts:
        if d.exists():
            words |= {w for w in d.read_text(errors="ignore").split() if re.fullmatch(r"[a-z]{2,10}", w)}
            break
    return sorted(words)
