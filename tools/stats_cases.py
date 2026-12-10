#!/usr/bin/env python3
"""Write the expected values of the report's statistics, from tools/py_stats.py, for crates/core/tests/stats.rs.

    tools/stats_cases.py [--seed 7]     rewrites crates/core/tests/data/stats.json

Each case is `[arguments, answer]`. The edges are listed by hand; the rest are drawn from the seed.
`z` is `statistics.NormalDist().inv_cdf` unrounded, in all three branches of its approximation;
`sdt` rounds it to two places.
"""
import json, random, sys
from pathlib import Path
from statistics import NormalDist

import py_stats

OUT = Path(__file__).resolve().parents[1] / "crates" / "core" / "tests" / "data" / "stats.json"
rng = random.Random(int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7)


def count(top):
    """A count up to `top`, small ones as likely as large ones."""
    return int(2 ** rng.uniform(0, top.bit_length())) - 1


wilson = [(0, 0), (0, 1), (1, 1), (0, 40), (40, 40), (1, 40), (39, 40), (20, 40), (74, 75), (0, 10**6), (10**6, 10**6), (1, 3), (37, 400)]
wilson += [(rng.randint(0, n), n) for n in (count(5000) + 1 for _ in range(40))]

# 0 against 6 is 1/32: a tie at the fifth decimal place, which only an exact sum rounds as Python does.
mcnemar = [(0, 0), (1, 0), (0, 1), (1, 1), (5, 5), (0, 5), (0, 6), (6, 0), (7, 0), (2, 1), (3, 16), (3, 40), (0, 13), (0, 14),
           (500, 500), (480, 520), (1500, 1700), (0, 2000), (30, 70)]
mcnemar += [(count(200), count(200)) for _ in range(40)]

sdt = [(0, 1, 0, 1), (1, 1, 0, 1), (0, 1, 1, 1), (19, 19, 9, 14), (14, 17, 1, 17), (0, 17, 0, 17), (17, 17, 17, 17), (17, 17, 0, 17),
       (0, 17, 17, 17), (8, 16, 8, 16), (0, 10**11, 10**11, 10**11), (10**6, 10**6, 0, 10**6), (0, 300, 300, 300)]
sdt += [(rng.randint(0, a), a, rng.randint(0, b), b) for a, b in ((count(3000) + 1, count(3000) + 1) for _ in range(40))]

z = [0.5, 0.075, 0.925, 0.0749, 0.9251, 1e-3, 1 - 1e-3, 1e-10, 1e-12, 1 - 1e-12, 1e-300, 5e-324, 1 - 2**-53, 0.25, 0.975]
z += [rng.random() for _ in range(20)] + [10 ** -rng.uniform(1, 200) for _ in range(20)]


def line(n, slope, offset, noise):
    xs = [rng.uniform(-20, 20) for _ in range(n)]
    return [(x, slope * x + offset + rng.gauss(0, noise)) for x in xs]


fit = [[], [(1.0, 2.0)], [(1.0, 2.0), (2.0, 3.0)], [(1.0, 2.0), (2.0, 3.0), (3.0, 5.0)], [(2.0, 1.0), (2.0, 5.0), (2.0, 9.0)],
       [(1.5, 3.0), (1.5, 3.0), (1.5, 3.0), (1.5, 3.0)], [(1.0, 4.0), (2.0, 4.0), (3.0, 4.0)], [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)],
       [(-1.0, 1.0), (0.0, 0.0), (1.0, -1.0)], [(1e9, 1.0), (1e9 + 1, 2.0), (1e9 + 2, 3.0)], [(0.1, 0.1), (0.2, 0.2), (0.3, 0.30000000000000004)],
       [(1e-9, 5.0), (2e-9, 6.0), (3e-9, 7.5)], [(12.25, -3.5), (-7.125, 4.0), (0.5, 0.25), (3.0, -1.0)]]
fit += [line(rng.randint(3, 60), rng.uniform(-2, 2), rng.uniform(-5, 5), rng.choice([0, 0.1, 3])) for _ in range(30)]

cases = {
    "wilson": [[a, py_stats.wilson(*a)] for a in wilson],
    "mcnemar": [[a, py_stats.mcnemar(*a)] for a in mcnemar],
    "sdt": [[a, py_stats.sdt(*a)] for a in sdt],
    "z": [[p, NormalDist().inv_cdf(p)] for p in z],
    "fit": [[pairs, py_stats.fit(pairs)] for pairs in fit],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(cases, indent=1) + "\n")
print(", ".join(f"{k} {len(v)}" for k, v in cases.items()))
