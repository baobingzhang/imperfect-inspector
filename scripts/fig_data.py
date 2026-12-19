#!/usr/bin/env python3
"""Per-(domain, checkpoint) inspection statistics for the TR figures.

Sources (read-only, same files as the reported numbers):
  scene, sql, bird, tool : data/instances_v4_ext.jsonl (19 checkpoints)
  sql, bird qwen2.5:14b  : instances_gen14_sqlbird.jsonl (only rows of model qwen2.5:14b)
  code                   : instances_code.jsonl
Validator: rule family on scene; structural OR judge elsewhere (code: original unit tests).
Output: results/cells.json with point estimates and 95% cluster-bootstrap intervals
(inputs resampled; B = 1000, seed 20261219).
"""
import collections
import json
import math
import pathlib
import random

HERE = pathlib.Path(__file__).resolve().parent
POL = HERE.parent / "data"
OUT = HERE.parent / "results"
B, SEED, MIN_ACC = 1000, 20261219, 30
FAMILY = {"llama3.1": "llama3", "llama3.2": "llama3"}


def accept(r):
    return (
        (not r["v_struct"])
        if r["domain"] == "scene"
        else not (r["v_struct"] or r["v_judge"])
    )


def load():
    rows = []
    for l in open(POL / "instances_v4_ext.jsonl"):
        rows.append(json.loads(l))
    for l in open(POL / "instances_gen14_sqlbird.jsonl"):
        r = json.loads(l)
        if r["model"] == "qwen2.5:14b":
            rows.append(r)
    for l in open(POL / "instances_code.jsonl"):
        rows.append(json.loads(l))
    for r in rows:
        r["fam"] = FAMILY.get(r["model"].split(":")[0], r["model"].split(":")[0])
    return rows


def stats(rs):
    """counts of the four inspection outcomes and derived rates."""
    n = len(rs)
    tp = sum(r["o_invalid"] and not accept(r) for r in rs)  # invalid, caught
    fn = sum(r["o_invalid"] and accept(r) for r in rs)  # invalid, escaped
    fp = sum((not r["o_invalid"]) and not accept(r) for r in rs)  # valid, rejected
    tn = n - tp - fn - fp  # valid, delivered
    con = [r for r in rs if r["o_invalid"] and r["layer"] == "content"]
    nan = float("nan")
    q = (tp + fn) / n
    beta = fn / (tp + fn) if tp + fn else nan
    phi = fp / (fp + tn) if fp + tn else nan
    acc = fn + tn
    r1 = fn / acc if acc else nan
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "q": q,
        "beta": beta,
        "phi": phi,
        "pV": (tp + fp) / n,
        "removal": tp / n,
        "r1": r1,
        "b": q - r1 if acc >= MIN_ACC else nan,
        "J": 1 - beta - phi,
        "beta_content": sum(accept(r) for r in con) / len(con) if con else nan,
        "n_acc": acc,
    }


def boot(rs, keys, rng):
    by = collections.defaultdict(list)
    for r in rs:
        by[r["cluster"]].append(r)
    cl = list(by)
    draws = {k: [] for k in keys}
    for _ in range(B):
        s = [x for c in (rng.choice(cl) for _ in cl) for x in by[c]]
        st = stats(s)
        for k in keys:
            if not math.isnan(st[k]):
                draws[k].append(st[k])
    ci = {}
    for k, v in draws.items():
        v.sort()
        ci[k] = (
            [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
            if len(v) > 20
            else None
        )
    return ci


def main():
    rng = random.Random(SEED)
    rows = load()
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["domain"], r["model"])].append(r)
    out = []
    for (d, m), rs in sorted(g.items()):
        st = stats(rs)
        st.update(
            domain=d,
            model=m,
            family=rs[0]["fam"],
            size_b=rs[0]["size_b"],
            ci=boot(rs, ["q", "beta", "phi", "removal", "b", "r1", "J"], rng),
        )
        out.append(st)
        print(
            f"{d:6s} {m:22s} n={st['n']:5d} q={st['q']:.3f} beta={st['beta']:.3f} "
            f"phi={st['phi']:.3f} removal={st['removal']:.3f} b={st['b']:.3f}",
            flush=True,
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cells.json").write_text(json.dumps(out, indent=1))
    print(len(out), "cells ->", OUT / "cells.json")


if __name__ == "__main__":
    main()
