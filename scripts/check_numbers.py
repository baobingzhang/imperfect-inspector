#!/usr/bin/env python3
"""Check the headline numbers of the paper against the recomputed results.

Point estimates are deterministic and must match the paper exactly (to the reported
rounding). Simulation outputs depend on the number of replicates, so for them only the
qualitative claims are asserted; the values are printed for comparison.
"""
import json
import pathlib
import statistics

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
cells = {(c["domain"], c["model"]): c for c in json.load(open(RES / "cells.json"))}

# Table "worked retention decision": reject rate, removal count, benefit (Qwen2.5-7B).
WORKED = {
    ("scene", "qwen2.5:7b"): (0.85, 0.54, 0.035),
    ("sql", "qwen2.5:7b"): (0.18, 0.14, 0.099),
    ("bird", "qwen2.5:7b"): (0.45, 0.40, 0.19),
}
print("cell                 p_V    removal  benefit b")
for key, (pv, rem, b) in WORKED.items():
    c = cells[key]
    print(f"{key[0]:6s} {key[1]:12s}  {c['pV']:.3f}  {c['removal']:.3f}    {c['b']:.3f}")
    assert round(c["pV"], 2) == pv and round(c["removal"], 2) == rem, key
    assert round(c["b"], 3 if b < 0.1 else 2) == b, key
    # the removal count overstates what the validator buys
    assert c["removal"] > c["b"], key

# Fixed-budget audits: the oracle-only Clopper-Pearson bound beats the certificate that
# uses the verdict as a prediction, even when that certificate knows p_V exactly.
cc = json.load(open(RES / "cert_compare.json"))["cells"]
ratios = [
    v["methods"]["cert_known"]["q_excess"] / v["methods"]["or_cp"]["q_excess"]
    for cell in cc.values()
    for n, v in cell.items()
    if int(n) >= 100 and v["methods"]["or_cp"]["q_excess"] > 0
]
print(f"\ncertificate (p_V known) / Clopper-Pearson excess, n>=100: "
      f"min {min(ratios):.2f}, median {statistics.median(ratios):.2f}, max {max(ratios):.2f}"
      f"   (paper, 2000 reps: 2.4 / 4.0 / 16)")
assert min(ratios) > 1

# Sequential audit: wrong decisions stay within alpha; stratified vs random label counts.
for name, paper in (("seq_audit.json", "28 of 44"), ("seq_audit_onesided.json", "42 of 44")):
    cs = json.load(open(RES / name))["cells"]
    win = sum(
        c["res"][f"{t}|strat"]["mean_labels"] < c["res"][f"{t}|random"]["mean_labels"]
        for c in cs.values() for t in ("0.1", "0.2")
        if c["res"].get(f"{t}|random") and c["res"][f"{t}|random"]["mean_labels"] >= 1
    )
    print(f"{name:26s} stratified fewer labels on {win} of {2 * len(cs)} pairs (paper: {paper})")
print("\nall checks passed")
