#!/usr/bin/env python3
"""Post hoc (round-5 review A-W7a): one-sided stratified betting test for the retirement
decision, replacing the two-sided per-stratum confidence sequences of sequential_audit.py.

b = p_V (r_0 - r_1), so with c = tau / p_V:
  keep   <=> reject H_K: r_0 - r_1 <= c      retire <=> reject H_R: r_0 - r_1 >= c.
Each H is composite; it is tested by the intersection supermartingale
  min over null pairs (m_0, m_1) of  M_0(m_0) * M_1(m_1)
(Spertus & Stark 2022; per-stratum betting martingales multiplied, since a label's
stratum is fixed before it is drawn). Bets lambda_t depend on past labels only, not on m,
(aGRAPA, Waudby-Smith & Ramdas 2024, clipped at 0 and at 0.9/m). The null boundary
m_0 = m_1 + c is checked on a K-point grid, the same approximation sequential_audit.py
makes for its confidence sequences. Each test runs
at level alpha; at most one of H_K, H_R is false, so P(wrong decision) <= alpha. Sampling
designs ('random', Neyman 'strat'), population, seeds, CAP and output format are those of
sequential_audit.py.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import zlib

import numpy as np
from sequential_audit import ALPHA, CAP, MIN_ACC, accept

K = 401
LCAP = 0.9


class Stratum:
    """Log capital of one-sided bets on a grid of means, vectorised over reps."""

    def __init__(self, reps, grid):
        self.g = grid[None, :]
        self.up = np.zeros((reps, grid.size))  # tests mean <= m (bets x high)
        self.dn = np.zeros((reps, grid.size))  # tests mean >= m (bets x low)
        self.n = np.zeros(reps)
        self.s = np.zeros(reps)
        self.v = np.full(reps, 0.25)

    def update(self, rows, x):
        n, s, v = self.n[rows], self.s[rows], self.v[rows]
        t = n + 1
        mu, sig2 = ((s + 0.5) / t)[:, None], (v / t)[:, None]
        d = mu - self.g  # aGRAPA bet, clipped at 0: never bet against the evidence
        lu = np.clip(d / (sig2 + d**2), 0, LCAP / np.maximum(self.g, 1e-9))
        ld = np.clip(-d / (sig2 + d**2), 0, LCAP / np.maximum(1 - self.g, 1e-9))
        xx = x[:, None]
        self.up[rows] += np.log1p(lu * (xx - self.g))
        self.dn[rows] += np.log1p(-ld * (xx - self.g))
        self.v[rows] = v + (x - (s + 0.5) / t) ** 2
        self.n[rows] = n + 1
        self.s[rows] = s + x


def run(LO, V, design, tau, reps, rng):
    pV = V.mean()
    if pV < tau:
        return np.zeros(reps, int), np.full(reps, -1)
    c = tau / pV
    pops = [LO[V == 1], LO[V == 0]]  # stratum 0 = rejected (r0), 1 = accepted (r1)
    g = np.linspace(0.0, 1.0 - c, K)
    st0, st1 = Stratum(reps, g + c), Stratum(reps, g)
    done = np.zeros(reps, bool)
    used = np.full(reps, CAP)
    dec = np.zeros(reps, int)
    thr = math.log(1 / ALPHA)
    for step in range(CAP):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        if design == "random":
            j = rng.integers(0, LO.size, act.size)
            x = LO[j].astype(float)
            st = 1 - V[j]
        else:
            n0, n1 = st0.n[act], st1.n[act]
            p0 = (st0.s[act] + 0.5) / (n0 + 1)
            p1 = (st1.s[act] + 0.5) / (n1 + 1)
            sd0, sd1 = np.sqrt(p0 * (1 - p0)), np.sqrt(p1 * (1 - p1))
            st = np.where(
                n0 < 10, 0, np.where(n1 < 10, 1, (n1 / sd1 < n0 / sd0).astype(int))
            )
            x = np.empty(act.size)
            for v in (0, 1):
                k = st == v
                x[k] = pops[v][rng.integers(0, pops[v].size, k.sum())]
        for v, S in ((0, st0), (1, st1)):
            k = st == v
            if k.any():
                S.update(act[k], x[k])
        keep = (st0.up + st1.dn).min(1) >= thr  # min over the H_K boundary
        ret = (st0.dn + st1.up).min(1) >= thr  # min over the H_R boundary
        keep &= ~done
        ret &= ~done & ~keep
        for msk, d in ((keep, 1), (ret, -1)):
            dec[msk] = d
            used[msk] = step + 1
            done |= msk
    return used, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--taus", type=float, nargs="*", default=[0.1, 0.2])
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--domains", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = {}
    for line in open(a.records):
        r = json.loads(line)
        if a.domains and r["domain"] not in a.domains:
            continue
        cells.setdefault(f"{r['domain']}|{r['model']}", []).append(r)
    out = {
        "alpha": ALPHA,
        "cap": CAP,
        "reps": a.reps,
        "test": "one-sided stratified betting",
        "cells": {},
    }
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
