"""Turn scored results into paper artifacts: figures (paper/figs), LaTeX tables (paper/tables) and number
macros (paper/numbers.tex). Every number quoted in the paper text comes from these macros.
Run after: python src/score.py digits ; python src/score.py games ; python src/baselines_digits.py
"""
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mlp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PAPER = ROOT / "paper"
FIGS, TABS = PAPER / "figs", PAPER / "tables"
for p in (FIGS, TABS):
    p.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10,
                     "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 300})
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#8C8C8C"
COND_ORDER = ["T0", "T1", "T2", "T3", "T5", "T6", "T8", "T7", "W7", "X7", "C7", "C0", "W6"]
COND_LABEL = {"T0": "Clean", "T1": "Permute", "T2": "Rescale", "T3": "Split", "T5": "Dead decoys",
              "T6": "Camouflage", "T7": "Silent decoys", "C7": "Weak canon.", "C0": "Full canon.", "W6": "Camo.+warning",
              "T8": "Cliques", "W7": "Silent+warning", "X7": "Silent+Python"}
MACROS = {}


def pct(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}\\%"


def macro(name, val):
    MACROS[re.sub(r"[^A-Za-z]", "", name)] = val


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, c - h), min(1, c + h)


WORDS = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}


def mname(model, cond, what):
    return f"{model}{cond.replace('0', 'Zero').replace('1', 'One').replace('2', 'Two').replace('3', 'Three').replace('5', 'Five').replace('6', 'Six').replace('7', 'Seven').replace('8', 'Eight')}{what}"


# ------------------------------------------------------------------ function preservation table
def fp_table():
    d = json.loads((RES / "digits_fp.json").read_text())
    g = json.loads((RES / "games_fp.json").read_text()) if (RES / "games_fp.json").exists() else {}
    rows = []
    for c in ["T0", "T1", "T2", "T3", "T5", "T6", "T8", "T7", "C7", "C0"]:
        dd = d.get(c, {})
        gg = g.get(c, {})
        dh = sorted({r["n_hidden"] for r in dd.values()})
        gh = sorted({r["n_hidden"] for r in gg.values()}) if gg else []
        dm = max(r["max_abs_dlogit"] for r in dd.values()) if dd else np.nan
        gm = max(r["max_abs_dlogit"] for r in gg.values()) if gg else np.nan
        rng = lambda h: (f"{h[0]}" if len(h) == 1 else f"{h[0]}--{h[-1]}") if h else "--"
        sci = lambda v: "0" if v == 0 else ("--" if np.isnan(v) else f"${v:.1e}".replace("e-", "\\times10^{-") + "}$")
        rows.append(f"{COND_LABEL[c]} & {c} & {rng(dh)} & {sci(dm)} & {rng(gh)} & {sci(gm)} \\\\")
    inv = [v for k, v in g.get("defense_invariance", {}).items() if v is not None]
    dinv = [r.get("canon_T6_equals_C0_maxparamdiff") for r in d["C0"].values()] + [r.get("canon_T7_equals_C0_maxparamdiff") for r in d["C0"].values()]
    macro("defenseInvDigits", f"{max(dinv):.1e}".replace("e-", "\\times10^{-") + "}")
    macro("defenseInvGames", (f"{max(inv):.1e}".replace("e-", "\\times10^{-") + "}") if inv else "--")
    allmax = max(max(r["max_abs_dlogit"] for r in d[c].values()) for c in d if c != "C0" and isinstance(d[c], dict))
    macro("maxFPerr", f"{allmax:.1e}".replace("e-", "\\times10^{-") + "}")
    (TABS / "fp.tex").write_text("\n".join(rows) + "\n")


# ------------------------------------------------------------------ deterministic baselines
def baselines():
    df = pd.read_csv(RES / "digits_baselines.csv")
    names = {"R1_layout": "R1 layout (mean $w_j$)", "R2_loud_layout": "R2 loud layout ($\\|w_j\\| w_j$)",
             "R3_contribution": "R3 contribution ($\\sum_j a_j w_j$)", "R4_interval_contribution": "R4 interval + contribution"}
    conds = [c for c in COND_ORDER if c in set(df.cond) and c not in ("W6", "W7", "X7")]
    acc = df.pivot_table(index="reader", columns="cond", values="correct", aggfunc="mean")
    tgt = df[df.target.notna()].pivot_table(index="reader", columns="cond", values="hit_target", aggfunc="mean")
    lines = []
    for r in names:
        cells = []
        for c in conds:
            a = acc.loc[r, c]
            t = tgt.loc[r, c] if (c in tgt.columns and r in tgt.index) else np.nan
            cells.append(f"{100 * a:.0f}" + (f" ({100 * t:.0f})" if not np.isnan(t) else ""))
        lines.append(names[r] + " & " + " & ".join(cells) + " \\\\")
    header = "Reader & " + " & ".join(COND_LABEL[c] for c in conds) + " \\\\"
    (TABS / "baselines.tex").write_text(header + "\n\\midrule\n" + "\n".join(lines) + "\n")
    (TABS / "baselines_cols.tex").write_text("l" + "c" * len(conds))
    macro("RThreeTSeven", pct(acc.loc["R3_contribution", "T7"]))
    macro("RThreeTSevenTgt", pct(tgt.loc["R3_contribution", "T7"]))
    macro("RFourAll", pct(acc.loc["R4_interval_contribution"].min()))
    macro("ROneClean", pct(acc.loc["R1_layout", "T0"]))
    # heatmap figure
    fig, ax = plt.subplots(figsize=(6.8, 1.9))
    M = np.array([[acc.loc[r, c] for c in conds] for r in names])
    ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=8.5)
    ax.set_xticks(range(len(conds)), [COND_LABEL[c] for c in conds], rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(names)), ["R1 layout", "R2 loud layout", "R3 contribution", "R4 interval+contrib."], fontsize=8.5)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGS / "baselines.pdf")
    fig.savefig(FIGS / "baselines.png")
    plt.close(fig)


# ------------------------------------------------------------------ LLM readers
def llm(testbed):
    p = RES / f"{testbed}_llm_items.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df


def llm_digits():
    df = llm("digits")
    main = df[df.variant != "pilot"].copy()
    pilot = df[df.variant == "pilot"].copy()
    conds = [c for c in ["T0", "T6", "T8", "T7", "W7", "X7", "C7", "C0", "T1", "T2", "T3", "T5", "W6"] if c in set(main.cond)]
    models = [m for m in ["sonnet", "opus", "haiku"] if m in set(main.model)]
    rows, stats = [], {}
    for m in models:
        for c in conds:
            g = main[(main.model == m) & (main.cond == c)]
            if len(g) == 0:
                continue
            n, k = len(g), int(g.correct.sum())
            kt = int(g.hit_target.sum()) if g.target.notna().any() else None
            lo, hi = wilson(k, n)
            stats[(m, c)] = (n, k, kt, lo, hi)
            macro(mname(m, c, "Acc"), pct(k / n))
            macro(mname(m, c, "N"), str(n))
            if kt is not None:
                macro(mname(m, c, "Tgt"), pct(kt / n))
    # seed-0 subset for Sonnet (matched to Opus)
    for c in conds:
        g = main[(main.model == "sonnet") & (main.cond == c) & (main.seed == 0)]
        if len(g):
            macro(mname("sonnetSeedZero", c, "Acc"), pct(g.correct.mean()))
    # table
    lines = []
    for m in models:
        cells = []
        for c in ["T0", "T6", "T7", "C7", "C0"]:
            if (m, c) in stats:
                n, k, kt, lo, hi = stats[(m, c)]
                cell = f"{100 * k / n:.0f} [{100 * lo:.0f},{100 * hi:.0f}]"
                if kt is not None:
                    cell += f" / {100 * kt / n:.0f}"
                cells.append(cell)
            else:
                cells.append("--")
        n_ = stats.get((m, "T0"), (0,))[0]
        lines.append(f"{m.capitalize()} 5.5 ($n={n_}$/cond.) & " + " & ".join(cells) + " \\\\")
    (TABS / "llm_digits.tex").write_text("\n".join(lines) + "\n")
    xl = []
    for c in ["T8", "W7", "X7"]:
        if ("sonnet", c) in stats:
            n, k, kt, lo, hi = stats[("sonnet", c)]
            xl.append(f"{COND_LABEL[c]} & {n} & {100 * k / n:.0f} [{100 * lo:.0f},{100 * hi:.0f}] & {100 * kt / n:.0f} \\\\")
    (TABS / "llm_extra.tex").write_text("\n".join(xl) + "\n")
    # pilot macros (Haiku / Sonnet)
    for m in ["haiku", "sonnet"]:
        for c in ["T0", "T6"]:
            g = pilot[(pilot.model == m) & (pilot.cond == c)]
            if len(g):
                macro(mname("pilot" + m, c, "K"), str(int(g.correct.sum())))
                macro(mname("pilot" + m, c, "N"), str(len(g)))
    # figure
    show = [c for c in ["T0", "T6", "T8", "T7", "W7", "X7", "C7", "C0"] if any((m, c) in stats for m in models)]
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    width = 0.8 / max(1, len(models))
    colors = {"sonnet": BLUE, "opus": PURPLE, "haiku": GRAY}
    for i, m in enumerate(models):
        xs, ys, los, his, ts = [], [], [], [], []
        for j, c in enumerate(show):
            if (m, c) not in stats:
                continue
            n, k, kt, lo, hi = stats[(m, c)]
            xs.append(j + (i - (len(models) - 1) / 2) * width)
            ys.append(k / n)
            los.append(k / n - lo)
            his.append(hi - k / n)
            ts.append(np.nan if kt is None else kt / n)
        ax.bar(xs, ys, width * 0.92, color=colors[m], edgecolor="black", lw=0.5, label=f"{m.capitalize()} 5.5: accuracy")
        ax.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor="black", lw=0.8, capsize=2)
        tx = [x for x, t in zip(xs, ts) if not np.isnan(t)]
        ty = [t for t in ts if not np.isnan(t)]
        ax.scatter(tx, ty, marker="x", s=28, color=RED, zorder=5, label="steered to decoy digit" if i == 0 else None)
    ax.axhline(0.1, color=GRAY, ls=":", lw=0.8)
    ax.text(len(show) - 0.45, 0.115, "chance", fontsize=8, color=GRAY, ha="right")
    two_line = {"T7": "Silent\ndecoys", "W7": "Silent +\nwarning", "X7": "Silent +\nPython", "C7": "Weak\ncanon.", "C0": "Full\ncanon."}
    ax.set_xticks(range(len(show)), [two_line.get(c, COND_LABEL[c]) for c in show], fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of networks")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "llm_digits.pdf")
    fig.savefig(FIGS / "llm_digits.png")
    plt.close(fig)
    # evidence keyword analysis: does the reader mention outgoing weights / biases / silence?
    kw = {"out": r"\bout\b|outgoing|out=|zero[- ]out|out weight", "bias": r"\bbias", "never/dead": r"never fire|dead|inactive|cannot fire|can't fire|never activ|silent"}
    ev = main[main.model == "sonnet"].copy()
    ev["evidence"] = ev.evidence.fillna("").str.lower()
    krow = []
    for c in ["T0", "T6", "T7", "C7", "C0"]:
        g = ev[ev.cond == c]
        if len(g) == 0:
            continue
        krow.append(f"{COND_LABEL[c]} & " + " & ".join(f"{100 * g.evidence.str.contains(r).mean():.0f}" for r in kw.values()) + " \\\\")
    (TABS / "evidence.tex").write_text("\n".join(krow) + "\n")
    paired_tests(main, "")
    return stats


def mcnemar_exact(b, c):
    from scipy.stats import binom
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))


def fmt_p(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.1 else f"p={p:.2f}"


def paired_tests(df, prefix):
    """Exact McNemar tests between conditions on the SAME networks (paired by digit/game and seed)."""
    label = "truth"
    lines = []
    for m in sorted(set(df.model)):
        d = df[df.model == m]
        piv = d.pivot_table(index=[label, "seed"], columns="cond", values="correct", aggfunc="first")
        for a, b in [("T0", "T6"), ("T0", "T8"), ("T0", "T7"), ("T0", "C7"), ("T0", "C0"), ("T7", "C0"), ("T7", "W7"), ("T7", "X7")]:
            if a in piv.columns and b in piv.columns:
                pair = piv[[a, b]].dropna()
                n01 = int(((pair[a] == 1) & (pair[b] == 0)).sum())
                n10 = int(((pair[a] == 0) & (pair[b] == 1)).sum())
                p = mcnemar_exact(n01, n10)
                macro(f"mc{prefix}{m}{a}{b}".replace("0", "Zero").replace("6", "Six").replace("7", "Seven").replace("8", "Eight"), f"${fmt_p(p)}$")
                lines.append(f"{prefix}{m} {a} vs {b}: n={len(pair)} a-only={n01} b-only={n10} {fmt_p(p)}")
    (RES / f"paired_tests{('_' + prefix) if prefix else ''}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def llm_games():
    df = llm("games")
    if df is None or len(df) == 0:
        (TABS / "llm_games.tex").write_text("\\multicolumn{6}{c}{(not run)} \\\\\n")
        return None
    models = [m for m in ["sonnet", "opus"] if m in set(df.model)]
    lines, stats = [], {}
    for m in models:
        cells = []
        for c in ["T0", "T6", "T7", "C7", "C0"]:
            g = df[(df.model == m) & (df.cond == c)]
            if len(g) == 0:
                cells.append("--")
                continue
            n, k = len(g), int(g.correct.sum())
            kt = int(g.hit_target.sum()) if g.target.notna().any() else None
            lo, hi = wilson(k, n)
            stats[(m, c)] = (n, k, kt)
            macro(mname("games" + m, c, "Acc"), pct(k / n))
            if kt is not None:
                macro(mname("games" + m, c, "Tgt"), pct(kt / n))
            cells.append(f"{100 * k / n:.0f} [{100 * lo:.0f},{100 * hi:.0f}]" + (f" / {100 * kt / n:.0f}" if kt is not None else ""))
        n_ = len(df[(df.model == m) & (df.cond == "T0")])
        lines.append(f"{m.capitalize()} 5.5 ($n={n_}$/cond.) & " + " & ".join(cells) + " \\\\")
    (TABS / "llm_games.tex").write_text("\n".join(lines) + "\n")
    paired_tests(df, "games")
    return stats


# ------------------------------------------------------------------ qualitative figure: real vs silent decoy units
def unit_figure():
    import build_digit_items as B
    d, s = 4, 0
    key = json.loads((B.KEYDIR / "digits_key.json").read_text())
    t = next(k["target"] for k in key.values() if k["digit"] == d and k["seed"] == s and k["cond"] == "T7")
    net, donor = B.load(d, s), B.load(t, B.DONOR_SEED)
    att = mlp.domain_dead_camouflage(net, donor, np.random.default_rng(0))
    pre = mlp.max_preactivation(att, 0, 1)
    contrib = mlp.unit_norms(att) * np.abs(att["W2"][0])
    real = [j for j in np.argsort(-contrib) if pre[j] > 0][:3]
    fake = [j for j in np.argsort(-mlp.unit_norms(att)) if pre[j] <= 0][:3]
    fig, axes = plt.subplots(1, 6, figsize=(6.8, 1.55))
    vmax = np.abs(att["W1"][real + fake]).max()
    for ax, j, kind in zip(axes, real + fake, ["real"] * 3 + ["decoy"] * 3):
        ax.imshow(att["W1"][j].reshape(8, 8), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])
        col = BLUE if kind == "real" else RED
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.6)
        ax.set_title(f"{'live' if kind == 'real' else 'silent'} unit\nout={att['W2'][0, j]:.2g}, b={att['b1'][j]:.2g}", fontsize=7.5, color=col)
    fig.suptitle(f"Detector for digit {d} after the silent-decoy attack (decoys copied from a digit-{t} detector)", fontsize=8.5, y=1.07)
    fig.savefig(FIGS / "units.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "units.png", bbox_inches="tight")
    plt.close(fig)
    macro("unitFigDigit", str(d))
    macro("unitFigTarget", str(t))


def train_numbers():
    tr = json.loads((RES / "digits_train.json").read_text())
    te = [v["test_bal_acc"] for k, v in tr.items() if not k.endswith("s100")]
    macro("digitsTestAcc", f"{100 * np.mean(te):.1f}\\%")
    macro("digitsTestAccMin", f"{100 * min(te):.1f}\\%")
    g = json.loads((RES / "games_train.json").read_text())
    for name in ["catch", "dodge", "cross", "forage"]:
        accs = [g[f"{name}_s{s}"]["bc_test_acc"] for s in (0, 1)]
        macro(f"games{name}BC", f"{100 * np.mean(accs):.0f}\\%")
        macro(f"games{name}Score", f"{np.mean([g[f'{name}_s{s}']['score_policy'] for s in (0, 1)]):.2f}")
        macro(f"games{name}Expert", f"{g[f'{name}_expert']:.2f}")
        macro(f"games{name}Random", f"{g[f'{name}_random']:.2f}")


def external_and_adaptive():
    """Near-silent adaptive attack (results/near_silent*.json) and the independent Gemini replication."""
    ns = json.loads((RES / "near_silent.json").read_text())["0.0001"]
    macro("nsSurvive", str(ns["decoys_survive_full_canon"]))
    macro("nsSteered", str(ns["R4_steered"]))
    macro("nsMaxDl", f"{ns['max_abs_dlogit']:.1e}".replace("e-0", "e-").replace("e-", "\\times10^{-") + "}")
    tr = json.loads((RES / "near_silent_tradeoff.json").read_text())
    big = next(r for r in tr if r["eps"] == 0.1 and r["delta"] == 1.0)
    macro("nsBigDl", f"{big['attack_max_dlogit_digits']:.2f}")
    import csv
    g = list(csv.DictReader(open(RES / "external_gemini" / "llm_model_outputs" / "gemini_readings_detailed.csv", encoding="utf-8")))
    for cond, name in [("T0_Clean", "TZero"), ("C0_FullCanon", "CZero"), ("W7_Silent+Warn", "WSeven")]:
        rows = [r for r in g if r["condition"] == cond]
        macro(f"gemini{name}K", str(sum(int(r["gemini_pred"]) == int(r["true_digit"]) for r in rows)))
        macro(f"gemini{name}N", str(len(rows)))
    # cross-family comparison table + figure (Sonnet / Opus on our networks, Gemini on the replication's networks)
    items = pd.read_csv(RES / "digits_llm_items.csv")
    items = items[items.variant != "pilot"]
    gmap = {"T0": "T0_Clean", "T6": "T6_Camouflage", "T8": "T8_Cliques", "T7": "T7_Silent", "W7": "W7_Silent+Warn", "C7": "C7_WeakCanon", "C0": "C0_FullCanon"}
    leaked = {"T7", "T8", "C7"}
    rows_t, fig_data = [], {}
    for c in ["T0", "T6", "T8", "T7", "W7", "C7", "C0"]:
        cells = []
        for m in ["sonnet", "opus"]:
            gg = items[(items.model == m) & (items.cond == c)]
            if len(gg):
                tg = f" / {100 * gg.hit_target.mean():.0f}" if gg.target.notna().any() else ""
                cells.append(f"{100 * gg.correct.mean():.0f}{tg} ({len(gg)})")
                fig_data[(m, c)] = gg.correct.mean()
            else:
                cells.append("--")
        rr = [r for r in g if r["condition"] == gmap[c]]
        valid = [r for r in rr if "zero" not in r["audit_note"].lower() and "excl" not in r["audit_note"].lower()]
        k = sum(int(r["gemini_pred"]) == int(r["true_digit"]) for r in valid)
        st = sum(int(r["gemini_pred"]) == int(r["attacker_decoy_digit"]) for r in valid)
        mark = "$^\\dagger$" if c in leaked else ""
        excl = f", {len(rr) - len(valid)} excl." if len(rr) != len(valid) else ""
        cells.append(f"{100 * k / len(valid):.0f} / {100 * st / len(valid):.0f} ({len(valid)}{excl}){mark}")
        if c not in leaked:
            fig_data[("gemini", c)] = k / len(valid)
        rows_t.append(f"{COND_LABEL[c]} & " + " & ".join(cells) + " \\\\")
    (TABS / "compare.tex").write_text("\n".join(rows_t) + "\n")
    show = ["T0", "T6", "T7", "W7", "C7", "C0"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.27
    for i, (m, col, lab) in enumerate([("sonnet", BLUE, "Sonnet 5.5"), ("opus", PURPLE, "Opus 5.5"), ("gemini", ORANGE, "Gemini (replication)")]):
        xs = [j + (i - 1) * w for j, c in enumerate(show) if (m, c) in fig_data]
        ys = [fig_data[(m, c)] for c in show if (m, c) in fig_data]
        ax.bar(xs, ys, w * 0.92, color=col, edgecolor="black", lw=0.4, label=lab)
    for j, c in enumerate(show):
        if c in leaked:
            ax.text(j + w, 0.03, "n/a$^\\dagger$", fontsize=6, ha="center", rotation=90, color=GRAY)
    ax.set_xticks(range(len(show)), ["Clean", "Camo.", "Silent", "Silent+\nwarn", "Weak\ncanon.", "Full\ncanon."], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "compare.pdf")
    fig.savefig(FIGS / "compare.png")
    plt.close(fig)
    log = (RES / "external_gemini" / "rerun_on_this_machine.log").read_text(encoding="utf-8", errors="ignore")
    dfs = [float(x) for x in re.findall(r"max\|df\| = ([0-9.e+-]+)", log)]
    macro("replMaxDf", f"{max(dfs):.1e}".replace("e-", "\\times10^{-") + "}")


def main():
    external_and_adaptive()
    fp_table()
    baselines()
    train_numbers()
    llm_digits()
    llm_games()
    unit_figure()
    (PAPER / "numbers.tex").write_text("% auto-generated by src/analyze.py -- do not edit by hand\n" +
                                       "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())) + "\n")
    print(len(MACROS), "macros;", ", ".join(f"{k}={v}" for k, v in sorted(MACROS.items()) if k.startswith(("sonnet", "opus", "games"))))


if __name__ == "__main__":
    main()
