#!/usr/bin/env python3
"""Audit until the retirement decision is made, with an anytime-valid guarantee.

For each eligible (domain, generator) cell (>= 30 accepted records) the cell's records
are the population. Labels arrive one at a time. Each verdict stratum v in {rejected,
accepted} carries a hedged-capital betting confidence sequence for r_v
(Waudby-Smith & Ramdas 2024, predictable plug-in lambda) at level 1 - alpha/2, so the
induced interval for b = p_V (r_0 - r_1) is a 1 - alpha confidence sequence. Sampling
stops as soon as the interval lies above tau (keep) or below tau (retire), or at CAP.

Designs: 'random' draws from the whole population (the stratum is whatever the label
falls in); 'strat' chooses the stratum by predictable Neyman allocation
(n_v / sd_v smallest), after 10 labels per stratum.
Registered criterion: wrong-decision rate <= alpha, and fewer mean
labels for 'strat' than 'random' on >= 2/3 of eligible (cell, tau) pairs.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALPHA = 0.05
GRID = np.linspace(0.0, 1.0, 501)
CAP = 3000
MIN_ACC = 30


def accept(r):
    if r["domain"] == "scene":
        return not r["v_struct"]
    return not (r["v_struct"] or r["v_judge"])


class CS:
    """Hedged betting confidence sequence for a [0,1] mean, vectorised over reps."""

    def __init__(self, reps, a):
        self.a = a
        self.lp = np.zeros((reps, GRID.size))  # log capital, positive bet
        self.lm = np.zeros((reps, GRID.size))
        self.out = np.zeros((reps, GRID.size), bool)  # ever excluded
        self.n = np.zeros(reps)
        self.s = np.zeros(reps)  # sum x
        self.v = np.full(reps, 0.25)  # running sum of squared deviations + 1/4

    def update(self, rows, x):
        n, s, v = self.n[rows], self.s[rows], self.v[rows]
        t = n + 1
        sig2 = v / t
        lam = np.sqrt(2 * math.log(2 / self.a) / (sig2 * t * np.log(t + 1)))
        lam = lam[:, None]
        m = GRID[None, :]
        lp = np.minimum(lam, 0.5 / np.maximum(m, 1e-9))
        lm = np.minimum(lam, 0.5 / np.maximum(1 - m, 1e-9))
        xx = x[:, None]
        self.lp[rows] += np.log1p(lp * (xx - m))
        self.lm[rows] += np.log1p(-lm * (xx - m))
        cap = np.logaddexp(self.lp[rows], self.lm[rows]) - math.log(2)
        self.out[rows] |= cap >= math.log(1 / self.a)
        mu = (s + 0.5) / t
        self.v[rows] = v + (x - mu) ** 2
        self.n[rows] = n + 1
        self.s[rows] = s + x

    def bounds(self):
        keep = ~self.out
        lo = np.where(keep.any(1), GRID[np.argmax(keep, 1)], np.nan)
        hi = np.where(
            keep.any(1), GRID[GRID.size - 1 - np.argmax(keep[:, ::-1], 1)], np.nan
        )
        return lo, hi


def run(LO, V, design, tau, reps, rng):
    """V: 1 = rejected. Returns labels used and decision per rep."""
    pV = V.mean()
    if pV < tau:  # b <= p_V < tau: retirement certified from verdicts alone
        return np.zeros(reps, int), np.full(reps, -1)
    pops = [LO[V == 1], LO[V == 0]]  # stratum 0 = rejected (r0), 1 = accepted (r1)
    cs = [CS(reps, ALPHA / 2), CS(reps, ALPHA / 2)]
    done = np.zeros(reps, bool)
    used = np.full(reps, CAP)
    dec = np.zeros(reps, int)  # +1 keep, -1 retire, 0 undecided
    allx, allv = LO, V
    for step in range(CAP):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        if design == "random":
            j = rng.integers(0, allx.size, act.size)
            x = allx[j].astype(float)
            st = 1 - allv[j]  # rejected -> 0
        else:
            n0, n1 = cs[0].n[act], cs[1].n[act]
            p0 = (cs[0].s[act] + 0.5) / (n0 + 1)
            p1 = (cs[1].s[act] + 0.5) / (n1 + 1)
            sd0, sd1 = np.sqrt(p0 * (1 - p0)), np.sqrt(p1 * (1 - p1))
            st = np.where(
                n0 < 10, 0, np.where(n1 < 10, 1, (n1 / sd1 < n0 / sd0).astype(int))
            )
            x = np.empty(act.size)
            for v in (0, 1):
                k = st == v
                x[k] = pops[v][rng.integers(0, pops[v].size, k.sum())]
        for v in (0, 1):
            k = st == v
            if k.any():
                cs[v].update(act[k], x[k])
        lo0, hi0 = cs[0].bounds()
        lo1, hi1 = cs[1].bounds()
        blo, bhi = pV * (lo0 - hi1), pV * (hi0 - lo1)
        both = (cs[0].n > 0) & (cs[1].n > 0)
        keep = both & ~done & (blo > tau)
        ret = both & ~done & (bhi < tau)
        for msk, d in ((keep, 1), (ret, -1)):
            dec[msk] = d
            used[msk] = step + 1
            done |= msk
    return used, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(ROOT / "data/instances_v2.jsonl"))
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--taus", type=float, nargs="*", default=[0.1, 0.2])
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = {}
    for line in open(a.records):
        r = json.loads(line)
        cells.setdefault(f"{r['domain']}|{r['model']}", []).append(r)
    out = {"alpha": ALPHA, "cap": CAP, "reps": a.reps, "cells": {}}
    t0 = time.time()
    for name, rs in sorted(cells.items()):
        LO = np.array([int(r["o_invalid"]) for r in rs])
        V = np.array([0 if accept(r) else 1 for r in rs])
        if (V == 0).sum() < MIN_ACC:
            continue
        b = LO.mean() - LO[V == 0].mean()
        out["cells"][name] = {"b": b, "p_V": V.mean(), "res": {}}
        for tau in a.taus:
            for design in ("random", "strat"):
                rng = np.random.default_rng(
                    [a.seed, int(tau * 1000), zlib.crc32((name + design).encode())]
                )
                used, dec = run(LO, V, design, tau, a.reps, rng)
                truth = 1 if b > tau else -1
                res = {
                    "mean_labels": float(used.mean()),
                    "median_labels": float(np.median(used)),
                    "wrong": float(np.mean(dec == -truth)),
                    "undecided": float(np.mean(dec == 0)),
                }
                out["cells"][name]["res"][f"{tau}|{design}"] = res
                print(
                    f"{name:22s} b={b:.3f} tau={tau} {design:6s} {res} [{time.time()-t0:.0f}s]",
                    flush=True,
                )
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
