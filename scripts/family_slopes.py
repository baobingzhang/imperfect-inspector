#!/usr/bin/env python3
"""Does the blind spot rise with capability across model families?

For every (domain, family, size) cell of the pooled record compute
  q, beta (validator family: rule/structural in scene, structural OR judge elsewhere),
  phi, p_V, payoff q(1-beta), benefit b = q - r1 with r1 = Pr[O=0 | accepted].
Then, per domain:
  * per-family OLS slope of beta on ln(params);
  * a pooled within-family slope (family fixed effects, common slope);
95% intervals by cluster bootstrap: inputs (storyboards / questions / samples) are
resampled jointly across families, since every family answers the same inputs.
Registered criterion: pooled within-family slope > 0 with lower bound
> 0, reported per domain.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]


def accept(r):
    if r["domain"] == "scene":
        return not r["v_struct"]
    return not (r["v_struct"] or r["v_judge"])


# Llama-3.2 1B/3B were derived from Llama-3.1 8B (pruning + distillation): one family.
FAMILY = {"llama3.1": "llama3", "llama3.2": "llama3"}
NOTION = "oracle"  # or "union": invalid iff the oracle OR the validator family rejects


def bad(r):
    return bool(r["o_invalid"] or (NOTION == "union" and not accept(r)))


def cell(rs):
    n = len(rs)
    inv = [r for r in rs if bad(r)]
    val = [r for r in rs if not bad(r)]
    acc = [r for r in rs if accept(r)]
    q = len(inv) / n
    beta = sum(accept(r) for r in inv) / len(inv) if inv else float("nan")
    phi = sum(not accept(r) for r in val) / len(val) if val else float("nan")
    pV = 1 - len(acc) / n
    r1 = sum(bad(r) for r in acc) / len(acc) if acc else float("nan")
    # content layer: oracle content rejections, plus (union) validator-only rejections,
    # which the oracle accepted and are therefore well-formed
    con = [r for r in inv if r["layer"] == "content" or not r["o_invalid"]]
    bc = sum(accept(r) for r in con) / len(con) if con else float("nan")
    return {"n": n, "n_acc": len(acc), "q": q, "beta": beta, "beta_content": bc,
            "phi": phi, "p_V": pV, "payoff": q * (1 - beta) if inv else 0.0,
            # Youden's J = 1 - beta - phi (post hoc, 2026-12-18): separates a loss of
            # discrimination from a move of the reject threshold
            "J": 1 - beta - phi,
            "b": q - r1 if len(acc) >= MIN_ACC else float("nan")}


MIN_ACC = 30  # b is reported only where at least this many outputs are accepted


def ols(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if not math.isnan(y)]
    if len(pts) < 2:
        return float("nan")
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else float("nan")


def within_slope(table, key):
    """common slope with family fixed effects: demean x and y within family."""
    num = den = 0.0
    for fam, cells in table.items():
        pts = [
            (math.log(s), c[key]) for s, c in cells.items() if not math.isnan(c[key])
        ]
        if len(pts) < 2:  # a family contributes a within-family contrast with >= 2 defined cells
            continue
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        num += sum((p[0] - mx) * (p[1] - my) for p in pts)
        den += sum((p[0] - mx) ** 2 for p in pts)
    return num / den if den else float("nan")


def tabulate(rows):
    t = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        f = r.get("family", r["model"].split(":")[0])
        t[FAMILY.get(f, f)][r["size_b"]].append(r)
    return {f: {s: cell(v) for s, v in sorted(d.items())} for f, d in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(ROOT / "data/instances_v2.jsonl"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--notion", choices=["oracle", "union"], default="oracle")
    a = ap.parse_args()
    global NOTION
    NOTION = a.notion
    rows = [json.loads(line) for line in open(a.records)]
    out = {}
    for dom in sorted({r["domain"] for r in rows}):
        R = [r for r in rows if r["domain"] == dom]
        table = tabulate(R)
        res = {
            "cells": {f: {str(s): c for s, c in cs.items()} for f, cs in table.items()},
            "family_slope": {},
            "within_slope": {},
        }
        by_cl = collections.defaultdict(list)
        for r in R:
            by_cl[r["cluster"]].append(r)
        cls = sorted(by_cl)
        rng = random.Random(20261216)
        boots = []
        for _ in range(a.boot):
            samp = [r for c in (rng.choice(cls) for _ in cls) for r in by_cl[c]]
            boots.append(tabulate(samp))
        # per-cell bootstrap intervals
        for fam, cs in table.items():
            for sz, c in cs.items():
                for key in ("q", "beta", "beta_content", "b", "payoff", "J"):
                    xs = sorted(x for x in (t.get(fam, {}).get(sz, {}).get(key, float("nan"))
                                            for t in boots) if not math.isnan(x))
                    res["cells"][fam][str(sz)][key + "_ci"] = (
                        [round(xs[int(.025 * len(xs))], 4), round(xs[int(.975 * len(xs)) - 1], 4)]
                        if len(xs) > 0.9 * a.boot else None)
        # leave-one-model-out range of the pooled within-family slope
        res["lomo"] = {}
        for key in ("beta", "beta_content", "q", "b"):
            pts = []
            for fam, cs in table.items():
                for sz in cs:
                    t2 = {f: {s2: c for s2, c in c2.items() if not (f == fam and s2 == sz)}
                          for f, c2 in table.items()}
                    pts.append(within_slope(t2, key))
            pts = [x for x in pts if not math.isnan(x)]
            res["lomo"][key] = [round(min(pts), 4), round(max(pts), 4)] if pts else None
        for key in ("beta", "beta_content", "q", "b", "payoff", "J"):
            pt = within_slope(table, key)
            bs = sorted(
                x for x in (within_slope(t, key) for t in boots) if not math.isnan(x)
            )
            res["within_slope"][key] = (
                [
                    round(pt, 4),
                    round(bs[int(0.025 * len(bs))], 4),
                    round(bs[int(0.975 * len(bs)) - 1], 4),
                ]
                if bs
                else None
            )
            for fam, cs in table.items():
                if len(cs) < 2:
                    continue
                xs = [math.log(s) for s in cs]
                p = ols(xs, [c[key] for c in cs.values()])
                fb = sorted(
                    x
                    for x in (
                        ols(
                            [math.log(s) for s in t.get(fam, {})],
                            [c[key] for c in t.get(fam, {}).values()],
                        )
                        for t in boots
                    )
                    if not math.isnan(x)
                )
                res["family_slope"].setdefault(fam, {})[key] = (
                    [
                        round(p, 4),
                        round(fb[int(0.025 * len(fb))], 4),
                        round(fb[int(0.975 * len(fb)) - 1], 4),
                    ]
                    if fb
                    else None
                )
        out[dom] = res
        print(
            dom,
            "within beta",
            res["within_slope"]["beta"],
            "b",
            res["within_slope"]["b"],
            {f: v.get("beta") for f, v in res["family_slope"].items()},
            flush=True,
        )
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
