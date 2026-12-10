#!/usr/bin/env python3
"""The report's statistics in plain Python: the formulas docs/additions.md names, for expected values in tests.

    tools/py_stats.py wilson K N | mcnemar LOST GAINED | sdt HITS NEEDS FALSE_ALARMS NO_TOOL | fit X1,Y1 X2,Y2 ...
"""
import math, sys
from statistics import NormalDist

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """The 95% Wilson score interval of k out of n, as fractions rounded to three places."""
    if n == 0:
        return None, None
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def mcnemar(lost, gained):
    """The exact two-sided McNemar test on the discordant rows."""
    n = lost + gained
    if n == 0:
        return 1.0
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2 ** n), 4)


def sdt(hits, needs, false_alarms, no_tool):
    """Sensitivity and bias with the log-linear correction, so a rate of 0 or 1 stays finite."""
    z = NormalDist().inv_cdf
    h, f = (hits + 0.5) / (needs + 1), (false_alarms + 0.5) / (no_tool + 1)
    return round(z(h) - z(f), 2), round(-(z(h) + z(f)) / 2, 2)


def fit(pairs):
    """Least squares of y on x: slope, offset, n. None under 3 pairs or when x does not vary."""
    n = len(pairs)
    if n < 3:
        return None
    mx, my = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    if sxx == 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in pairs) / sxx
    return round(slope, 3), round(my - slope * mx, 3), n


if __name__ == "__main__":
    name, args = sys.argv[1], sys.argv[2:]
    if name == "fit":
        print(fit([tuple(map(float, a.split(","))) for a in args]))
    else:
        print({"wilson": wilson, "mcnemar": mcnemar, "sdt": sdt}[name](*map(int, args)))
