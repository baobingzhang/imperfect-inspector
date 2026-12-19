#!/usr/bin/env python3
"""Post hoc: the benefit of a validator in a regenerate loop, from the outputs already
sampled (no new generation).

Each input x has n_x sampled outputs per model (3 seeds; scene up to 12). Policy with
budget K: draw outputs for x in random order without replacement; serve the first one the
validator accepts; if none of the first K is accepted, serve the K-th. Its delivered risk,
averaged over the order exactly:
    P(no accept in K) = C(rej, K) / C(n, K)
    risk(x) = (1 - P0) * inv_acc/acc + P0 * inv_rej/rej
(given at least one accept among the first K, the first accept is uniform over the
accepted outputs; given none, the K-th is uniform over the rejected ones).
Benefit b_K = q - mean_x risk(x); b_1 = 0. Compared with the discard-case benefit
b = q - r1 and the removal count q(1-beta) of the same cell. 95% cluster bootstrap.
Usage: regen_benefit.py --records X --out Y [--K 3] [--boot 1000]
"""
import argparse
import collections
import json
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from family_slopes import accept


def cell(groups, K):
    """groups: list of per-input lists of (accepted, invalid) for one model."""
    n_all = sum(len(g) for g in groups)
    q = sum(o for g in groups for _, o in g) / n_all
    acc = [(a, o) for g in groups for a, o in g if a]
    inv = [(a, o) for g in groups for a, o in g if o]
    r1 = sum(o for _, o in acc) / len(acc) if len(acc) >= 30 else float("nan")
    beta = sum(a for a, _ in inv) / len(inv) if inv else float("nan")
    risk = []
    for g in groups:
        n, k = len(g), min(K, len(g))
        A = [o for a, o in g if a]
        Rj = [o for a, o in g if not a]
        p0 = math.comb(len(Rj), k) / math.comb(n, k)
        r = 0.0
        if A:
            r += (1 - p0) * sum(A) / len(A)
        if Rj:
            r += p0 * sum(Rj) / len(Rj)
        risk.append((r, n))
    # weight inputs by their output count so that b_1 = 0 exactly
    risk_K = sum(r * n for r, n in risk) / n_all
    return {
        "q": q,
        "removal": q * (1 - beta) if inv else 0.0,
        "b_discard": q - r1,
        "b_regen": q - risk_K,
        "risk_regen": risk_K,
    }


def table(rows, K):
    t = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        t[r["model"]][r["cluster"]].append((accept(r), bool(r["o_invalid"])))
    return {m: cell(list(g.values()), K) for m, g in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.records)]
    res = {}
    for dom in sorted({r["domain"] for r in rows}):
        R = [r for r in rows if r["domain"] == dom]
        pt = table(R, a.K)
        by_cl = collections.defaultdict(list)
        for r in R:
            by_cl[r["cluster"]].append(r)
        cls = sorted(by_cl)
        rng = random.Random(20261217)
        bs = []
        for _ in range(a.boot):
            samp = []
            for i, c in enumerate(rng.choice(cls) for _ in cls):
                # a resampled input keeps its outputs together: relabel duplicates
                samp += [dict(r, cluster=f"{c}#{i}") for r in by_cl[c]]
            bs.append(table(samp, a.K))
        for m in pt:
            for k in ("b_discard", "b_regen", "removal"):
                xs = sorted(b[m][k] for b in bs if not math.isnan(b[m][k]))
                pt[m][k + "_ci"] = (
                    [
                        round(xs[int(0.025 * len(xs))], 4),
                        round(xs[int(0.975 * len(xs)) - 1], 4),
                    ]
                    if len(xs) > 0.9 * a.boot
                    else None
                )
        res[dom] = pt
        for m in sorted(
            pt, key=lambda m: (m.split(":")[0], float(m.split(":")[1][:-1]))
        ):
            c = pt[m]
            print(
                f"{dom:6s} {m:14s} q {c['q']:.3f} removal {c['removal']:.3f} "
                f"b_discard {c['b_discard']:+.3f} {c['b_discard_ci']}  "
                f"b_regen{a.K} {c['b_regen']:+.3f} {c['b_regen_ci']}",
                flush=True,
            )
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
