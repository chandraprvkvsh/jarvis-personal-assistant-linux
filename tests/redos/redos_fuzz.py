"""ReDoS guard helpers: collect every compiled pattern in a package, and fuzz one pattern with adversarial strings.

Run as a script (always in a SUBPROCESS, so a stuck regex can be killed):
  python redos_fuzz.py collect <package> [<package> ...]   -> JSON list of {"where", "pattern", "flags"} on stdout
  python redos_fuzz.py fuzz                                 -> reads a JSON list of {"where","pattern","flags"} on stdin,
                                                               prints a JSON list of {"where", "slow": [...]} on stdout

Adversarial strings are built from the pattern's own literal characters (re._parser): runs of 50k of each distinct
literal char, of spaces, of digits, of 'a'; alternating pairs of the pattern's adjacent literal chars; and repeats of the
pattern's literal words (and those words minus their last char), with and without a trailing space. Each of search,
fullmatch and finditer runs under a 1.0 s SIGALRM budget (the regex engine checks signals, so the alarm interrupts it).
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import re
import signal
import sys
import time
from typing import Any

N = 50_000
BUDGET_S = 1.0
_MAX_STRINGS = 90


# ---- collection ----------------------------------------------------------------------------------------------------
def _patterns_in(obj: Any, depth: int) -> list[re.Pattern[str]]:
    if isinstance(obj, re.Pattern):
        return [obj] if isinstance(obj.pattern, str) else []
    if depth <= 0:
        return []
    out: list[re.Pattern[str]] = []
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            out += _patterns_in(k, depth - 1) + _patterns_in(v, depth - 1)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in list(obj):
            out += _patterns_in(v, depth - 1)
    return out


def collect(packages: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Every str pattern at module level, in module-level dicts/lists/tuples/sets (two levels deep, so a dict of tuples
    of patterns counts), and in class attributes of classes defined in the module. Returns (patterns, import errors)."""
    seen: set[tuple[str, int]] = set()
    found: list[dict[str, Any]] = []
    errors: list[str] = []
    for pkg_name in packages:
        pkg = importlib.import_module(pkg_name)
        names = [pkg_name] + [
            m.name
            for m in pkgutil.walk_packages(
                pkg.__path__, pkg_name + ".", onerror=lambda n: errors.append(f"{n}: walk")
            )
        ]
        for name in names:
            if name.endswith(".__main__"):  # running a CLI entry point is not importing a module
                continue
            try:
                mod = importlib.import_module(name)
            except BaseException as e:  # noqa: BLE001 - an optional dependency missing is reported, not hidden
                errors.append(f"{name}: {type(e).__name__}: {e}")
                continue
            items: list[tuple[str, Any]] = list(vars(mod).items())
            for attr, val in list(items):
                if isinstance(val, type) and getattr(val, "__module__", None) == name:
                    items += [(f"{attr}.{a}", v) for a, v in vars(val).items()]
            for attr, val in items:
                if isinstance(val, type(sys)) or callable(val) and not isinstance(val, re.Pattern):
                    continue
                for p in _patterns_in(val, 2):
                    key = (p.pattern, p.flags)
                    if key in seen:
                        continue
                    seen.add(key)
                    found.append({"where": f"{name}.{attr}", "pattern": p.pattern, "flags": int(p.flags)})
            for line, pat, flags in _inline_patterns(mod):
                key = (pat, flags)
                if key not in seen:
                    seen.add(key)
                    found.append({"where": f"{name}:{line} (inline)", "pattern": pat, "flags": flags})
    return found, errors


_RE_FUNCS = {"compile", "search", "match", "fullmatch", "sub", "subn", "split", "findall", "finditer"}
_FLAG_NAMES = {
    "I": re.I,
    "IGNORECASE": re.I,
    "M": re.M,
    "MULTILINE": re.M,
    "S": re.S,
    "DOTALL": re.S,
    "X": re.X,
    "VERBOSE": re.X,
    "A": re.A,
    "ASCII": re.A,
    "U": re.U,
    "UNICODE": re.U,
}


def _flags_of(node: Any) -> int | None:
    import ast

    if node is None:
        return 0
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "re":
        return int(_FLAG_NAMES.get(node.attr, -1)) if node.attr in _FLAG_NAMES else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        a, b = _flags_of(node.left), _flags_of(node.right)
        return None if a is None or b is None else a | b
    return None


def _inline_patterns(mod: Any) -> list[tuple[int, str, int]]:
    """Patterns written inline (`re.search(r"...", s)`) never sit in a module attribute: read them from the source.
    Only a literal string (or an implicit concatenation of literals) with literal re.* flags is taken."""
    import ast

    path = getattr(mod, "__file__", None)
    if not path or not path.endswith(".py"):
        return []
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
    except (OSError, SyntaxError):
        return []
    out: list[tuple[int, str, int]] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _RE_FUNCS
        ):
            continue
        if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "re") or not node.args:
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            continue
        flag_node = next((k.value for k in node.keywords if k.arg == "flags"), None)
        if flag_node is None:
            pos = {
                "compile": 1,
                "search": 2,
                "match": 2,
                "fullmatch": 2,
                "split": 3,
                "findall": 2,
                "finditer": 2,
                "sub": 4,
                "subn": 4,
            }[node.func.attr]
            flag_node = node.args[pos] if len(node.args) > pos else None
        flags = _flags_of(flag_node)
        if flags is None:
            continue
        try:
            flags = int(
                re.compile(first.value, flags).flags
            )  # the same normalised flags a module-level Pattern has
        except re.error:
            continue
        out.append((node.lineno, first.value, flags))
    return out


# ---- adversarial strings -------------------------------------------------------------------------------------------
def _literal_runs(tree: Any, runs: list[str], chars: set[str]) -> None:
    """Walk a parsed pattern: collect literal characters and maximal runs of consecutive literals (words)."""
    from re import _constants as C  # type: ignore[attr-defined]

    cur: list[str] = []

    def flush() -> None:
        if cur:
            runs.append("".join(cur))
            cur.clear()

    for op, av in tree:
        if op is C.LITERAL:
            ch = chr(av)
            chars.add(ch)
            cur.append(ch)
            continue
        flush()
        if op is C.IN:
            for sub_op, sub_av in av:
                if sub_op is C.LITERAL:
                    chars.add(chr(sub_av))
                elif sub_op is C.RANGE:
                    chars.update({chr(sub_av[0]), chr(sub_av[1])})
                elif sub_op is C.CATEGORY:
                    chars.update(_CATEGORY_CHARS.get(str(sub_av), ""))
        elif op is C.BRANCH:
            for alt in av[1]:
                _literal_runs(alt, runs, chars)
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT, C.POSSESSIVE_REPEAT):
            _literal_runs(av[2], runs, chars)
        elif op is C.SUBPATTERN:
            _literal_runs(av[3], runs, chars)
        elif op in (C.ASSERT, C.ASSERT_NOT):
            _literal_runs(av[1], runs, chars)
        elif op is C.ATOMIC_GROUP:
            _literal_runs(av, runs, chars)
        elif op is C.GROUPREF_EXISTS:
            _literal_runs(av[1], runs, chars)
            if av[2] is not None:
                _literal_runs(av[2], runs, chars)
        elif op is C.CATEGORY:
            chars.update(_CATEGORY_CHARS.get(str(av), ""))
    flush()


_CATEGORY_CHARS = {
    "CATEGORY_DIGIT": "1",
    "CATEGORY_NOT_DIGIT": "a",
    "CATEGORY_SPACE": " \t\n",
    "CATEGORY_NOT_SPACE": "a",
    "CATEGORY_WORD": "a1_",
    "CATEGORY_NOT_WORD": " .",
}


def adversarial(pattern: str, flags: int) -> list[tuple[str, str]]:
    """(label, text) pairs: the strings most likely to expose super-linear backtracking in this pattern."""
    from re import _parser as P  # type: ignore[attr-defined]

    runs: list[str] = []
    chars: set[str] = set()
    try:
        _literal_runs(P.parse(pattern, flags), runs, chars)
    except Exception:  # noqa: BLE001 - an unparsable pattern still gets the generic strings
        pass
    out: dict[str, str] = {}

    def add(label: str, unit: str) -> None:
        if unit and len(out) < _MAX_STRINGS:
            out.setdefault(label, (unit * (N // len(unit) + 1))[:N])

    for base in (" ", "1", "a", "\n", ".", ",", "1 ", "a ", "1.", "1:", "a1"):
        add(f"run {base!r}", base)
    for ch in sorted(c for c in chars if c.isprintable() or c in "\t\n"):
        add(f"run {ch!r}", ch)
    words = sorted({w.lower() for w in runs if w.strip()}, key=lambda w: (-len(w), w))
    for w in words[:20]:
        add(f"word {w!r}", w)
        add(f"word {w!r}+space", w.strip() + " ")
        if len(w) > 1:
            add(f"near {w[:-1]!r}", w[:-1])
            add(f"near {w[:-1]!r}+space", w[:-1].strip() + " ")
    for w in words:
        for a, b in zip(w, w[1:], strict=False):
            if a != b:
                add(f"pair {a + b!r}", a + b)
    return list(out.items())


# ---- fuzzing -------------------------------------------------------------------------------------------------------
class _Timeout(Exception):
    pass


def _alarm(*_: object) -> None:
    raise _Timeout


def fuzz_one(pattern: str, flags: int) -> list[str]:
    """The (string, operation, seconds) of every probe that hit the 1.0 s budget; [] = clean."""
    rx = re.compile(pattern, flags)
    slow: list[str] = []
    signal.signal(signal.SIGALRM, _alarm)
    ops = (
        ("search", rx.search),
        ("fullmatch", rx.fullmatch),
        ("finditer", lambda s: sum(1 for _ in rx.finditer(s))),
    )
    for label, text in adversarial(pattern, flags):
        for op_name, op in ops:
            t0 = time.perf_counter()
            signal.setitimer(signal.ITIMER_REAL, BUDGET_S)
            try:
                op(text)
            except _Timeout:
                slow.append(f"{label} {op_name} >{BUDGET_S}s")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            dt = time.perf_counter() - t0
            if dt >= BUDGET_S and not (slow and slow[-1].startswith(f"{label} {op_name}")):
                slow.append(f"{label} {op_name} {dt:.2f}s")
        if len(slow) >= 3:  # enough evidence; keep the run short
            break
    return slow


def main(argv: list[str]) -> int:
    if argv[:1] == ["collect"]:
        found, errors = collect(argv[1:])
        json.dump({"patterns": found, "errors": errors}, sys.stdout)
        return 0
    if argv[:1] == ["fuzz"]:
        items = json.load(sys.stdin)
        json.dump(
            [{"where": it["where"], "slow": fuzz_one(it["pattern"], it["flags"])} for it in items], sys.stdout
        )
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
