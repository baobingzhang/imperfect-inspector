#!/usr/bin/env python3
"""Does validator-side information tighten what an oracle
audit certifies?

Each (domain, generator) cell's records are treated as a finite population whose truth
is known. For n oracle labels drawn i.i.d. (with replacement) from the cell, each method
returns (a) a one-sided 95% upper bound on q = Pr[O=0], and (b) a two-sided 95% CI on the
retirement benefit b = q - r1, r1 = Pr[O=0 | V=1] (delivered risk if the validator is
kept and its rejections are dropped). We record mean excess / width and coverage over
REPS replicates. The validator runs on every output in deployment, so stratum weights
p_v are taken as known (the cell population's).

Usage: python3 cert_compare.py --reps 2000 --out ../results/<dir>/cert_compare.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import zlib

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALPHA = 0.05


# ------------------------------------------------------------------ helpers
def cp_upper(k, n, a):
    """One-sided Clopper-Pearson upper bound, vectorised; n may be 0 -> 1."""
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    out = np.ones_like(k)
    ok = (n > 0) & (k < n)
    out[ok] = stats.beta.ppf(1 - a, k[ok] + 1, n[ok] - k[ok])
    return out


def cp_lower(k, n, a):
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    out = np.zeros_like(k)
    ok = (n > 0) & (k > 0)
    out[ok] = stats.beta.ppf(a, k[ok], n[ok] - k[ok] + 1)
    return out


def eb_upper_mat(x, delta, rng_width):
    """Maurer-Pontil empirical Bernstein as used in the manuscript (rows = reps)."""
    n = x.shape[1]
    m = x.mean(1)
    v = x.var(1, ddof=1)
    lg = math.log(2 / delta)
    return m + np.sqrt(2 * v * lg / n) + 7 * rng_width * lg / (3 * (n - 1))


def betting_upper(x, alpha, grid=400):
    """Waudby-Smith & Ramdas (2024) predictable plug-in betting, one-sided upper
    bound for the mean of X in [0,1]; anytime-valid (Ville), evaluated at n."""
    reps, n = x.shape
    t = np.arange(1, n + 1)
    csum = np.cumsum(x, 1)
    dev = (
        x - np.concatenate([np.full((reps, 1), 0.5), (0.5 + csum[:, :-1]) / t[1:]], 1)
    ) ** 2
    s2 = (
        0.25 + np.concatenate([np.zeros((reps, 1)), np.cumsum(dev, 1)[:, :-1]], 1)
    ) / t
    lam0 = np.sqrt(2 * math.log(1 / alpha) / (n * s2))  # fixed-n plug-in
    lo = x.mean(1)
    ub = np.ones(reps)
    ms = np.linspace(0, 1, grid + 1)[1:]
    # scan m from high to low; ub = smallest m not rejected scanning downward
    rejected_above = np.ones(reps, bool)
    for m in ms[::-1]:
        lam = np.minimum(lam0, 0.75 / max(1 - m, 1e-9))  # keep 1+lam(m-X)>0 for X in [0,1]
        logk = np.cumsum(np.log1p(lam * (m - x)), 1)
        rej = logk.max(1) >= math.log(1 / alpha)
        newly = rejected_above & ~rej & (m >= lo)
        ub[newly] = m
        rejected_above &= rej | (m < lo)
        # once a rep has a non-rejected m we keep the largest such m (first found)
        rejected_above &= ~newly
    ub[rejected_above] = lo[rejected_above]
    return ub


def wilson(k, n, a):
    """two-sided Wilson score interval at level 1-a (vectorised); n=0 -> [0,1]."""
    z = stats.norm.ppf(1 - a / 2)
    n = np.asarray(n, float)
    k = np.asarray(k, float)
    nn = np.maximum(n, 1)
    p = k / nn
    den = 1 + z * z / nn
    c = (p + z * z / (2 * nn)) / den
    h = z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / den
    lo = np.where(n > 0, c - h, 0.0)
    hi = np.where(n > 0, c + h, 1.0)
    return p, lo, hi


def newcombe(k0, n0, k1, n1, a):
    """Newcombe (1998, method 10) hybrid score interval for p0 - p1."""
    p0, l0, u0 = wilson(k0, n0, a)
    p1, l1, u1 = wilson(k1, n1, a)
    d = p0 - p1
    return (d - np.sqrt((p0 - l0) ** 2 + (u1 - p1) ** 2),
            d + np.sqrt((u0 - p0) ** 2 + (p1 - l1) ** 2))


def neyman(sd, w, n, floor=10):
    a = w * sd
    if a.sum() <= 0:
        a = w.copy()
    k = np.maximum(floor, np.round(n * a / a.sum())).astype(int)
    while k.sum() > n:
        k[np.argmax(k)] -= 1
    return k


# ------------------------------------------------------------------ methods
def run_cell(LO, V, J, n, reps, rng):
    """LO: 1 if oracle-invalid; V: 1 if structural validator rejects; J: judge rejects."""
    N = len(LO)
    q = LO.mean()
    pV = V.mean()
    r0 = LO[V == 1].mean() if (V == 1).any() else 0.0
    r1 = LO[V == 0].mean() if (V == 0).any() else 0.0
    b = q - r1
    res = {}

    idx = rng.integers(0, N, size=(reps, n))
    x = LO[idx].astype(float)
    v = V[idx]
    k = x.sum(1)

    def put(name, ub=None, lo_hi=None):
        if ub is not None:
            res.setdefault(name, {})["q_excess"] = float(np.mean(ub - q))
            res[name]["q_cover"] = float(np.mean(ub >= q))
        if lo_hi is not None:
            lo, hi = lo_hi
            res.setdefault(name, {})["b_width"] = float(np.mean(hi - lo))
            res[name]["b_cover"] = float(np.mean((lo <= b) & (b <= hi)))

    # --- q: oracle-only baselines
    put("or_eb", ub=eb_upper_mat(x, ALPHA, 1.0))
    put("or_cp", ub=cp_upper(k, np.full(reps, n), ALPHA))
    put("or_bet", ub=betting_upper(x, ALPHA))
    # --- q: the manuscript's certificate (n_cal=500 validator verdicts, Hoeffding)
    pv_cal = rng.binomial(500, pV, size=reps) / 500
    d = x - v  # D = L_O - L_V
    put(
        "cert_orig",
        ub=pv_cal + math.sqrt(math.log(1 / 0.025) / 1000) + eb_upper_mat(d, 0.025, 2.0),
    )
    # same certificate with p_V known exactly (as every other method assumes)
    put("cert_known", ub=pV + eb_upper_mat(d, ALPHA, 2.0))
    # --- q: PPI++ (f = L_V, unlabeled mean known), power-tuned lambda, normal CI
    cov = ((x - x.mean(1, keepdims=True)) * (v - v.mean(1, keepdims=True))).sum(1) / (
        n - 1
    )
    varf = v.var(1, ddof=1)
    lam = np.where(varf > 0, cov / np.maximum(varf, 1e-12), 0.0)
    est = lam * pV + (x - lam[:, None] * v).mean(1)
    se = np.sqrt(((x - lam[:, None] * v).var(1, ddof=1)) / n)
    put("ppi_pp", ub=est + stats.norm.ppf(1 - ALPHA) * se)

    # --- stratified on V (Neyman allocation from a 20% pilot split equally)
    w = np.array([1 - pV, pV])
    strata = [np.flatnonzero(V == 0), np.flatnonzero(V == 1)]
    strata = [s if len(s) else np.array([0]) for s in strata]
    ubs_cp, ubs_w, blo_cp, bhi_cp, blo_w, bhi_w = ([] for _ in range(6))
    blo_nc, bhi_nc = [], []
    for r in range(reps):
        pilot = max(10, n // 10)
        sds = []
        draws = []
        for s in strata:
            dd = LO[s[rng.integers(0, len(s), pilot)]]
            draws.append(dd)
            p = (dd.sum() + 0.5) / (pilot + 1)
            sds.append(math.sqrt(p * (1 - p)))
        sds = np.array(sds)
        # q-target allocation and b-target allocation share the pilot
        for target in ("q", "b"):
            ww = w if target == "q" else np.array([1.0, 1.0])
            alloc = neyman(sds, ww, n - 2 * pilot)
            kk, nn = [], []
            for j, s in enumerate(strata):
                extra = LO[s[rng.integers(0, len(s), alloc[j])]]
                allx = np.concatenate([draws[j], extra])
                kk.append(allx.sum())
                nn.append(len(allx))
            kk = np.array(kk, float)
            nn = np.array(nn, float)
            ph = kk / nn
            if target == "q":
                ubs_cp.append(float((w * cp_upper(kk, nn, ALPHA / 2)).sum()))
                se = math.sqrt(float((w**2 * ph * (1 - ph) / nn).sum()) + 1e-12)
                ubs_w.append(float((w * ph).sum() + stats.norm.ppf(1 - ALPHA) * se))
            else:
                a4 = ALPHA / 4
                lo = pV * (
                    cp_lower(kk[1:2], nn[1:2], a4)[0] - cp_upper(kk[:1], nn[:1], a4)[0]
                )
                hi = pV * (
                    cp_upper(kk[1:2], nn[1:2], a4)[0] - cp_lower(kk[:1], nn[:1], a4)[0]
                )
                blo_cp.append(lo)
                bhi_cp.append(hi)
                bh = pV * (ph[1] - ph[0])
                se = pV * math.sqrt(float((ph * (1 - ph) / nn).sum()) + 1e-12)
                z = stats.norm.ppf(1 - ALPHA / 2)
                blo_w.append(bh - z * se)
                bhi_w.append(bh + z * se)
                l_, h_ = newcombe(kk[1], nn[1], kk[0], nn[0], ALPHA)
                blo_nc.append(pV * float(l_))
                bhi_nc.append(pV * float(h_))
    put("strat_v_cp", ub=np.array(ubs_cp))
    put("strat_v_wald", ub=np.array(ubs_w))

    # --- b under random sampling (counts per stratum are random)
    n1 = v.sum(1)
    n0 = n - n1
    k1 = (x * v).sum(1)
    k0 = k - k1
    a4 = ALPHA / 4
    put(
        "rnd_cp",
        lo_hi=(
            pV * (cp_lower(k1, n1, a4) - cp_upper(k0, n0, a4)),
            pV * (cp_upper(k1, n1, a4) - cp_lower(k0, n0, a4)),
        ),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        p1 = np.where(n1 > 0, k1 / np.maximum(n1, 1), 0.5)
        p0 = np.where(n0 > 0, k0 / np.maximum(n0, 1), 0.5)
        se = pV * np.sqrt(
            p1 * (1 - p1) / np.maximum(n1, 1) + p0 * (1 - p0) / np.maximum(n0, 1)
        )
    z = stats.norm.ppf(1 - ALPHA / 2)
    put("rnd_wald", lo_hi=(pV * (p1 - p0) - z * se, pV * (p1 - p0) + z * se))
    l_, h_ = newcombe(k1, n1, k0, n0, ALPHA)
    put("rnd_newc", lo_hi=(pV * l_, pV * h_))
    put("strat_v_newc", lo_hi=(np.array(blo_nc), np.array(bhi_nc)))
    put("strat_v_cp", lo_hi=(np.array(blo_cp), np.array(bhi_cp)))
    put("strat_v_wald", lo_hi=(np.array(blo_w), np.array(bhi_w)))

    return {
        "N": int(N),
        "q": float(q),
        "p_V": float(pV),
        "r0": float(r0),
        "r1": float(r1),
        "b": float(b),
        "methods": res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--ns", type=int, nargs="*", default=[100, 200, 400, 800])
    ap.add_argument("--cells", nargs="*", default=None, help="domain|model filter")
    ap.add_argument("--records", default=str(ROOT / "data/instances_v2.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--validator", choices=["family", "struct"], default="family")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.records)]
    cells = {}
    for r in rows:
        cells.setdefault(f"{r['domain']}|{r['model']}", []).append(r)
    out = {"alpha": ALPHA, "reps": a.reps, "seed": a.seed, "validator": a.validator, "cells": {}}
    t0 = time.time()
    for name in sorted(cells):
        if a.cells and name not in a.cells:
            continue
        rs = cells[name]
        LO = np.array([int(r["o_invalid"]) for r in rs])
        # validator under audit: same family as the measurement section
        # (rules in scene; structural OR judge elsewhere) unless --validator struct
        V = np.array([int(r["v_struct"] or (a.validator == "family"
                                             and r["domain"] != "scene" and r["v_judge"]))
                      for r in rs])
        J = np.array([int(r["v_judge"]) for r in rs])
        out["cells"][name] = {}
        for n in a.ns:
            rng = np.random.default_rng([a.seed, n, zlib.crc32(name.encode())])
            out["cells"][name][str(n)] = run_cell(LO, V, J, n, a.reps, rng)
            m = out["cells"][name][str(n)]["methods"]
            print(
                f"{name:24s} n={n:4d} "
                + " ".join(
                    f"{k}:{v.get('q_excess', float('nan')):.3f}/{v.get('q_cover', float('nan')):.3f}"
                    for k, v in m.items()
                    if "q_excess" in v
                ),
                f"[{time.time()-t0:.0f}s]",
                flush=True,
            )
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
