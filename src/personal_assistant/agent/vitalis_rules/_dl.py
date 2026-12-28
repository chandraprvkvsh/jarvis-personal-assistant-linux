"""Pure-Python Damerau-Levenshtein distance (unrestricted: adjacent transpositions count as one edit), with the call shape
of `rapidfuzz.distance.DamerauLevenshtein.distance`. Used only when rapidfuzz is not installed. Tokens are words (short),
so the quadratic table is tiny; the engine only calls it for tokens whose length is within the cutoff of a rule word."""

from __future__ import annotations


class DamerauLevenshtein:
    @staticmethod
    def distance(a: str, b: str, *, score_cutoff: int | None = None) -> int:
        la, lb = len(a), len(b)
        if score_cutoff is not None and abs(la - lb) > score_cutoff:
            return score_cutoff + 1
        last: dict[str, int] = {}
        inf = la + lb
        d = [[inf] * (lb + 2) for _ in range(la + 2)]
        for i in range(la + 1):
            d[i + 1][1] = i
        for j in range(lb + 1):
            d[1][j + 1] = j
        for i in range(1, la + 1):
            seen = 0
            for j in range(1, lb + 1):
                i1, j1 = last.get(b[j - 1], 0), seen
                cost = 1
                if a[i - 1] == b[j - 1]:
                    cost, seen = 0, j
                d[i + 1][j + 1] = min(
                    d[i][j] + cost,
                    d[i + 1][j] + 1,
                    d[i][j + 1] + 1,
                    d[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1),
                )
            last[a[i - 1]] = i
        dist = d[la + 1][lb + 1]
        return score_cutoff + 1 if score_cutoff is not None and dist > score_cutoff else dist
