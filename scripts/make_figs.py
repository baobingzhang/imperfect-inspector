#!/usr/bin/env python3
"""Candidate figures for the TR manuscript (vector PDF + PNG preview).

Data: results/cells.json (fig_data.py) and the other JSONs in results/.
Palette: validated categorical slots (dataviz reference, light mode); text stays in
text inks; every coloured series is also direct-labelled.
"""
import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
RES = HERE.parent / "results"
CELLS = json.load(open(RES / "cells.json"))

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
INK, INK2, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
COL1, COL2 = 3.5, 7.16  # IEEE column / page width, inches

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Nimbus Roman",
            "STIXGeneral",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
    }
)
DOM = {
    "scene": "Scene specifications",
    "sql": "Spider (SQL)",
    "bird": "BIRD (SQL)",
    "tool": "BFCL (tool calls)",
    "code": "HumanEval+ (code)",
}


def cells(domain, family=None):
    out = [
        c
        for c in CELLS
        if c["domain"] == domain and (family is None or c["family"] == family)
    ]
    return sorted(out, key=lambda c: c["size_b"])


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200
    )
    plt.close(fig)
    print("wrote", name)


def size_label(c):
    s = c["size_b"]
    return f"{s:g}B"


# ---------------------------------------------------------------- A. outcome profile
def fig_profile():
    doms = ["scene", "sql", "bird", "code"]
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 2.05), sharey=True)
    segs = [
        ("tp", "invalid, rejected", BLUE),
        ("fn", "invalid, accepted (escape)", ORANGE),
        ("fp", "valid, rejected", YELLOW),
        ("tn", "valid, accepted", "#d9e8fb"),
    ]
    for ax, d in zip(axes, doms):
        cs = cells(d, "qwen2.5")
        xs = range(len(cs))
        bottom = [0.0] * len(cs)
        for key, lab, col in segs:
            h = [c[key] / c["n"] for c in cs]
            ax.bar(
                xs,
                h,
                bottom=bottom,
                color=col,
                width=0.72,
                edgecolor="white",
                linewidth=0.8,
                label=lab,
            )
            bottom = [b + v for b, v in zip(bottom, h)]
        for i, c in enumerate(cs):
            if not math.isnan(c["b"]):
                ax.plot([i - 0.36, i + 0.36], [c["b"], c["b"]], color=INK, lw=1.2)
        ax.set_xticks(list(xs), [size_label(c) for c in cs])
        ax.set_title(DOM[d], color=INK)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of outputs")
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Line2D([0], [0], color=INK, lw=1.2))
    lab.append("benefit $b=q-r_1$")
    fig.legend(
        h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.15)
    )
    fig.supxlabel("Qwen2.5 generator size", y=-0.03, fontsize=8, color=INK)
    save(fig, "A_profile_qwen")


# ---------------------------------------------------------------- B. ROC-plane drift
def fig_roc():
    doms = ["sql", "bird"]
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.25), sharey=True)
    fams = sorted({c["family"] for c in CELLS})
    for ax, d in zip(axes, doms):
        for J in (0.25, 0.5, 0.75):
            ax.plot([0, 1 - J], [J, 1], color=GRID, lw=0.6, zorder=0)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls="--", zorder=0)
        for f in fams:
            cs = cells(d, f)
            if len(cs) < 2:
                continue
            x = [c["phi"] for c in cs]
            y = [1 - c["beta"] for c in cs]
            hi = f == "qwen2.5"
            col, lw, z = (BLUE, 1.3, 3) if hi else (GREY, 0.7, 2)
            ax.plot(x, y, color=col, lw=lw, zorder=z)
            ax.scatter(
                x,
                y,
                s=[6 + 4 * math.log(c["size_b"] * 2 + 1) ** 2 for c in cs],
                color=col,
                edgecolor="white",
                linewidth=0.5,
                zorder=z + 1,
            )
            if hi:
                ax.annotate(
                    "",
                    xy=(x[-1], y[-1]),
                    xytext=(x[-2], y[-2]),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2),
                    zorder=4,
                )
                ax.text(
                    x[0],
                    y[0],
                    f" {size_label(cs[0])}",
                    color=INK,
                    fontsize=6.5,
                    va="bottom",
                )
                ax.text(
                    x[-1],
                    y[-1],
                    f" {size_label(cs[-1])}",
                    color=INK,
                    fontsize=6.5,
                    va="top",
                )
        ax.set_xlim(0, 0.45)
        ax.set_ylim(0, 1.02)
        ax.set_title(DOM[d], color=INK)
        ax.set_xlabel(r"false-reject rate $\varphi$")
    axes[0].set_ylabel(r"detection rate $1-\beta$")
    for ax in axes:
        ax.text(0.31, 0.24, "$J=0$", color=INK2, fontsize=6.5)
    handles = [
        Line2D(
            [0],
            [0],
            color=BLUE,
            lw=1.3,
            marker="o",
            ms=3,
            label="Qwen2.5 (0.5B to largest)",
        ),
        Line2D(
            [0], [0], color=GREY, lw=0.7, marker="o", ms=3, label="six other families"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.18),
    )
    save(fig, "B_roc_drift")


# ---------------------------------------------------------------- C. removal vs benefit
def fig_gap():
    doms = ["scene", "sql", "bird", "code"]
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 1.95), sharey=True, sharex=True)
    for ax, d in zip(axes, doms):
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls="--", zorder=0)
        cs = [c for c in cells(d) if not math.isnan(c["b"])]
        for c in cs:
            hi = c["family"] == "qwen2.5"
            ci = c["ci"].get("b")
            col = BLUE if hi else GREY
            if ci:
                ax.plot([c["removal"]] * 2, ci, color=col, lw=0.6, alpha=0.8, zorder=2)
            ax.scatter(
                c["removal"],
                c["b"],
                s=14 if hi else 9,
                color=col,
                edgecolor="white",
                linewidth=0.4,
                zorder=3 if hi else 2,
            )
        ax.set_title(DOM[d], color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.1, 1)
        ax.set_xlabel("removal count $q(1-\\beta)$")
        ax.text(0.62, 0.70, "$b$ = count", color=INK2, fontsize=6.5, rotation=36)
    axes[0].set_ylabel("benefit $b=q-r_1$")
    handles = [
        Line2D([0], [0], color=BLUE, marker="o", lw=0.6, ms=3, label="Qwen2.5"),
        Line2D([0], [0], color=GREY, marker="o", lw=0.6, ms=3, label="other families"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.18),
    )
    save(fig, "C_removal_vs_benefit")


# ---------------------------------------------------------------- D. blind spot vs size
def fig_beta():
    doms = ["scene", "sql", "bird", "code"]
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 1.95), sharey=True)
    fams = sorted({c["family"] for c in CELLS})
    for ax, d in zip(axes, doms):
        for f in fams:
            cs = cells(d, f)
            if len(cs) < 2:
                continue
            hi = f == "qwen2.5"
            x = [math.log(c["size_b"]) for c in cs]
            y = [c["beta"] for c in cs]
            col = BLUE if hi else GREY
            if hi:
                lo = [c["ci"]["beta"][0] for c in cs]
                up = [c["ci"]["beta"][1] for c in cs]
                ax.fill_between(x, lo, up, color=BLUE, alpha=0.15, lw=0, zorder=1)
            ax.plot(
                x,
                y,
                color=col,
                lw=1.3 if hi else 0.7,
                marker="o",
                ms=3 if hi else 2,
                zorder=3 if hi else 2,
            )
        ticks = [0.5, 1, 2, 4, 8, 14]
        ax.set_xticks([math.log(t) for t in ticks], [f"{t:g}" for t in ticks])
        ax.set_title(DOM[d], color=INK)
        ax.set_xlabel("parameters (B, log scale)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(r"blind spot $\beta$")
    handles = [
        Line2D(
            [0], [0], color=BLUE, lw=1.3, marker="o", ms=3, label="Qwen2.5 (95% band)"
        ),
        Line2D(
            [0], [0], color=GREY, lw=0.7, marker="o", ms=2, label="six other families"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.18),
    )
    save(fig, "D_beta_size")


# ---------------------------------------------------------------- E. delivered risk
def fig_delivered():
    rg = json.load(open(RES / "sqlbird_regen_K3.json"))
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.9), sharey=True)
    for ax, d in zip(axes, ["sql", "bird"]):
        cs = cells(d, "qwen2.5")
        x = range(len(cs))
        q = [c["q"] for c in cs]
        r1 = [c["r1"] for c in cs]
        rr = [rg[d][c["model"]]["risk_regen"] for c in cs]
        ax.fill_between(x, r1, q, color=BLUE, alpha=0.12, lw=0)
        ax.plot(x, q, color=INK2, lw=1.2, marker="o", ms=3, label="no validator, $q$")
        ax.plot(
            x,
            rr,
            color=ORANGE,
            lw=1.2,
            marker="s",
            ms=3,
            label="3-draw regenerate loop",
        )
        ax.plot(
            x,
            r1,
            color=BLUE,
            lw=1.2,
            marker="^",
            ms=3,
            label="validator, discard, $r_1$",
        )
        ax.set_xticks(list(x), [size_label(c) for c in cs])
        ax.set_title(DOM[d], color=INK)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("invalid rate of delivered output")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.2)
    )
    save(fig, "E_delivered_risk")


# ---------------------------------------------------------------- F. certification
def fig_cert():
    cc = json.load(open(RES / "cert_compare.json"))["cells"]
    ns = [50, 100, 200, 400]
    by = {}
    for key, per_n in cc.items():
        d = key.split("|")[0]
        for n in ns:
            m = per_n[str(n)]["methods"]
            for meth in ("or_cp", "cert_known", "cert_orig", "or_bet"):
                if meth in m:
                    by.setdefault((d, meth), {}).setdefault(n, []).append(
                        m[meth]["q_excess"]
                    )
    doms = [d for d in ["scene", "sql", "bird", "tool"] if (d, "or_cp") in by]
    fig, axes = plt.subplots(1, len(doms), figsize=(COL2, 1.8), sharey=True)
    style = {
        "or_cp": (BLUE, "oracle-only, exact (Clopper-Pearson)", "o"),
        "cert_known": (ORANGE, "proxy-corrected, $p_V$ known", "s"),
        "cert_orig": (GREY, "proxy-corrected, $p_V$ estimated", "^"),
    }
    for ax, d in zip(axes, doms):
        for meth, (col, lab, mk) in style.items():
            ys = [sorted(by[(d, meth)][n])[len(by[(d, meth)][n]) // 2] for n in ns]
            ax.plot(ns, ys, color=col, marker=mk, ms=3, lw=1.2, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.set_title(DOM[d], color=INK)
        ax.set_xlabel("oracle labels $n$")
    axes[0].set_ylabel("median excess of the\nupper bound over $q$")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2)
    )
    save(fig, "F_cert_width")


# ---------------------------------------------------------------- G. sequential audit
def fig_seq():
    files = {
        "two-sided union bound (registered)": RES
        / "seq_audit.json",
        "one-sided betting test (post hoc)": RES
        / "seq_audit_onesided.json",
    }
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.35), sharex=True, sharey=True)
    for ax, (title, f) in zip(axes, files.items()):
        cs = json.load(open(f))["cells"]
        xs, ys = [], []
        for key, c in cs.items():
            for tau in ("0.1", "0.2"):
                r = c["res"].get(f"{tau}|random")
                s = c["res"].get(f"{tau}|strat")
                if not r or not s or r["mean_labels"] < 1:
                    continue
                xs.append(r["mean_labels"])
                ys.append(s["mean_labels"])
        win = sum(y < x for x, y in zip(xs, ys))
        npairs = 2 * len(cs)
        ax.plot([5, 4000], [5, 4000], color=INK2, lw=0.7, ls="--")
        ax.scatter(
            xs,
            ys,
            s=16,
            color=[BLUE if y < x else ORANGE for x, y in zip(xs, ys)],
            edgecolor="white",
            linewidth=0.4,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, color=INK, fontsize=7)
        ax.text(
            0.04,
            0.97,
            f"stratified fewer: {win} of {npairs} pairs\n({npairs - len(xs)} need no labels)",
            transform=ax.transAxes,
            color=INK,
            fontsize=6.5,
            va="top",
        )
        ax.set_xlabel("labels, random audit")
    axes[0].set_ylabel("labels, verdict-stratified")
    save(fig, "G_seq_labels")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or [
        "profile",
        "roc",
        "gap",
        "beta",
        "delivered",
        "cert",
        "seq",
    ]
    for w in which:
        globals()[f"fig_{w}"]()
