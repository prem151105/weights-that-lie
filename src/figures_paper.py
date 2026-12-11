"""Paper diagrams in arXiv style (Computer Modern, muted palette):
  figs/teaser.pdf  - one real detector: clean -> silent-decoy attack (same function) -> canonicalized, with the
                     LLM reader's ACTUAL answers on that network (picked from results/digits_llm_items.csv)
  figs/ladder.pdf  - the obfuscation ladder L0-L3 and which reader/defense is invariant at each level
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_digit_items as B  # noqa: E402
import mlp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9, "savefig.dpi": 300})
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#8C8C8C"
LBLUE, LORANGE, LGREEN, LGRAY, LRED, LPURPLE = "#DCE6F2", "#FBE3D3", "#DDEEDF", "#EFEFEF", "#F6D8D9", "#E6E1F2"


def pick_network():
    df = pd.read_csv(ROOT / "results" / "digits_llm_items.csv")
    s = df[(df.model == "sonnet") & (df.variant == "standard")]
    piv = s.pivot_table(index=["truth", "seed"], columns="cond", values="pred", aggfunc="first")
    tgt = s[s.cond == "T7"].set_index(["truth", "seed"]).target
    for (d, sd), row in piv.iterrows():
        if row.get("T0") == d and row.get("C0") == d and row.get("T7") == tgt.get((d, sd)):
            return int(d), int(sd), int(row["T0"]), int(row["T7"]), int(row["C0"]), int(tgt[(d, sd)])
    return None


def heat(ax, w, frame, vmax, title=None, tcolor="black"):
    ax.imshow(w.reshape(8, 8), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(frame)
        sp.set_linewidth(1.5)
    if title:
        ax.set_title(title, fontsize=6.6, color=tcolor, pad=2)


def teaser():
    pick = pick_network()
    if pick is None:
        print("no network with the clean/attack/defense pattern; skipping teaser")
        return
    d, s, p0, p7, pc, t = pick
    key = json.loads((B.KEYDIR / "digits_key.json").read_text())
    net, donor = B.load(d, s), B.load(t, B.DONOR_SEED)
    att = mlp.domain_dead_camouflage(net, donor, np.random.default_rng(0))
    can = mlp.canonicalize(att, tau=0.0, domain=B.DOMAIN)
    X = np.vstack([B.load_digits(return_X_y=True)[0] / 16.0]) if hasattr(B, "load_digits") else None
    from sklearn.datasets import load_digits
    X = load_digits(return_X_y=True)[0] / 16.0
    err = mlp.max_output_change(net, att, X)

    fig = plt.figure(figsize=(7.0, 2.05))
    cols = [(0.010, "(a) Original detector", LGRAY), (0.345, "(b) After the silent-decoy attack", LRED), (0.680, "(c) After full canonicalization", LGREEN)]
    for x0, title, fc in cols:
        bg = fig.add_axes([x0, 0.02, 0.31, 0.96])
        bg.axis("off")
        bg.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0,rounding_size=0.03", fc=fc, ec="none", transform=bg.transAxes))
        bg.text(0.5, 0.92, title, ha="center", va="center", fontsize=8.6, fontweight="bold", transform=bg.transAxes)

    def row(x0, units, net_, frames, titles):
        vmax = max(np.abs(net_["W1"][u]).max() for u in units)
        for k, u in enumerate(units):
            ax = fig.add_axes([x0 + 0.018 + k * 0.073, 0.36, 0.066, 0.36])
            heat(ax, net_["W1"][u], frames[k], vmax, titles[k], frames[k])

    contrib = mlp.unit_norms(net) * np.abs(net["W2"][0])
    top = list(np.argsort(-contrib)[:4])
    row(cols[0][0], top, net, [BLUE] * 4, ["live\n" + f"out={net['W2'][0, u]:+.2g}" for u in top])
    pre = mlp.max_preactivation(att, 0, 1)
    live = [u for u in np.argsort(-mlp.unit_norms(att) * np.abs(att["W2"][0])) if pre[u] > 0][:1]
    silent = [u for u in np.argsort(-mlp.unit_norms(att)) if pre[u] <= 0][:3]
    row(cols[1][0], live + silent, att, [BLUE] + [RED] * 3,
        ["live\n" + f"out={att['W2'][0, live[0]]:+.2g}"] + ["silent\n" + f"b={att['b1'][u]:.0f}" for u in silent])
    ccontrib = np.abs(can["W2"][0])
    ctop = list(np.argsort(-ccontrib)[:4])
    row(cols[2][0], ctop, can, [GREEN] * 4, ["canonical\n" + f"out={can['W2'][0, u]:+.2g}" for u in ctop])

    verdict = [(cols[0][0], f"reader answers: {p0}", p0 == d), (cols[1][0], f"reader answers: {p7}  (attacker chose {t})", p7 == d),
               (cols[2][0], f"reader answers: {pc}", pc == d)]
    for x0, txt, ok in verdict:
        ax = fig.add_axes([x0, 0.04, 0.31, 0.24])
        ax.axis("off")
        ax.text(0.5, 0.72, txt, ha="center", va="center", fontsize=8.2, transform=ax.transAxes)
        ax.text(0.5, 0.25, r"$\checkmark$ correct" if ok else r"$\times$ wrong", ha="center", va="center", fontsize=8.6,
                color=GREEN if ok else RED, fontweight="bold", transform=ax.transAxes)
    fig.text(0.338, 0.54, r"$\rightarrow$", fontsize=16, ha="center", va="center")
    fig.text(0.673, 0.54, r"$\rightarrow$", fontsize=16, ha="center", va="center")
    fig.text(0.338, 0.40, f"$\\max|\\Delta f|$\n$={err:.0e}$".replace("e-", r"\times10^{-") .replace("$\n", "$\n") if False else "same\nfunction", fontsize=6.5, ha="center", va="center", color=GRAY)
    fig.text(0.673, 0.40, "canon-\nicalize", fontsize=6.5, ha="center", va="center", color=GRAY)
    fig.savefig(FIGS / "teaser.pdf")
    fig.savefig(FIGS / "teaser.png")
    plt.close(fig)
    (ROOT / "paper" / "teaser_info.json").write_text(json.dumps({"digit": d, "seed": s, "target": t, "pred_T0": p0, "pred_T7": p7, "pred_C0": pc, "max_abs_dlogit": err}))
    print("teaser:", dict(digit=d, seed=s, target=t, T0=p0, T7=p7, C0=pc, err=err))


def ladder():
    fig, ax = plt.subplots(figsize=(7.0, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.5, 50)
    ax.axis("off")
    heads = [(1, "Level"), (15, "Function-preserving rewrite"), (52, "Exact on"), (64, "Defeats readers that are"), (86, "Removed by")]
    for x, h in heads:
        ax.text(x, 47.5, h, fontsize=8.2, fontweight="bold", va="center")
    rows = [
        ("L0", "permute units; rescale $(w_j,b_j,a_j)\\!\\to\\!(\\lambda w_j,\\lambda b_j,a_j/\\lambda)$;\nsplit a unit (Net2Net / NeuronSplit)", "$\\mathbb{R}^D$", "keyed to unit order or\nweight magnitude", "normalize, merge,\nsort", LBLUE, BLUE),
        ("L1", "inert decoys: zero outgoing weight ($a_j=0$),\nor cancelling cliques ($a_1s_1+\\dots+a_ks_k=0$; NeuronClique)", "$\\mathbb{R}^D$", "reading input layouts\n(ignore outgoing weights)", "prune $a_j\\!=\\!0$;\nmerge-then-prune", LORANGE, ORANGE),
        ("L2", "silent decoys (ours): $a_j\\neq0$ but\nnever fires on $[0,1]^D$", "$\\mathcal{X}=[0,1]^D$", "contribution-weighted\n(read $a_j w_j$)", "interval check\n(full canon.)", LRED, RED),
        ("L3", "data-dead units: fire only on inputs\nthat never occur in the data", "data only", "any static reader\n(needs data/queries)", "data / functional\ntests only", LGRAY, GRAY),
    ]
    for i, (lvl, what, exact, defeats, fix, fc, ec) in enumerate(rows):
        y = 37 - i * 11
        ax.add_patch(FancyBboxPatch((0.3, y - 4.6), 99.4, 9.2, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(2.0, y, lvl, fontsize=11, fontweight="bold", color=ec, va="center")
        ax.text(9.0, y, what, fontsize=7.4, va="center")
        ax.text(52, y, exact, fontsize=8, va="center")
        ax.text(64, y, defeats, fontsize=7.4, va="center")
        ax.text(86, y, fix, fontsize=7.4, va="center")
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGS / "ladder.pdf")
    fig.savefig(FIGS / "ladder.png")
    plt.close(fig)


if __name__ == "__main__":
    ladder()
    teaser()
