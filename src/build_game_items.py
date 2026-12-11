"""Blinded 'which game is this policy for?' items (MIT-style reading task) for the four grid games.

Conditions: T0 clean, T6 camouflage (dead decoys + shrink + permute), T7 adaptive domain-dead decoys,
C0 full defense (interval-aware canonical form, == canon(T6) == canon(T7)), C7 weak defense on T7.
Decoys come from a donor policy (seed 100) of a different game.
"""
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import games  # noqa: E402
import mlp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
NETS = ROOT / "nets" / "games"
ITEMS = ROOT / "items" / "games"
BATCHES = ROOT / "batches" / "games"
KEYDIR = pathlib.Path(os.environ.get("WSP_KEYDIR", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "answer_keys")))
for p in (ITEMS, BATCHES, KEYDIR):
    p.mkdir(parents=True, exist_ok=True)
CONDS = ["T0", "T6", "T7", "C0", "C7"]
DOMAIN = (0.0, 1.0)
CH = ["agent", "objects", "hazards"]


def load(g, s):
    z = np.load(NETS / f"{g}_s{s}.npz")
    return {k: z[k].astype(np.float64) for k in z.files}


def decoys(donor, rng, n, target_norm):
    contrib = mlp.unit_norms(donor) * np.linalg.norm(donor["W2"], axis=0)
    order = np.argsort(-contrib)
    rows, outs = [], []
    for i in range(n):
        j = order[i % len(order)]
        r = donor["W1"][j] * (1.0 + 0.05 * rng.standard_normal(donor["W1"].shape[1]))
        rows.append(r * target_norm / (np.linalg.norm(r) + 1e-12))
        outs.append(donor["W2"][:, j] / (np.linalg.norm(donor["W2"][:, j]) + 1e-12))
    return np.array(rows), np.array(outs).T  # outs: (A, n) unit-norm columns


def quiet(net, shrink=0.1):
    q = mlp.copy(net)
    q["W1"] *= shrink
    q["b1"] *= shrink
    q["W2"] /= shrink
    return q


def camouflage(net, donor, rng, decoy_scale=3.0):
    ref = np.median(mlp.unit_norms(net))
    q = quiet(net)
    rows, _ = decoys(donor, rng, mlp.n_hidden(net), decoy_scale * ref)
    b = np.array([donor["b1"].mean()] * len(rows)) * 0  # biases irrelevant for dead units; keep 0-ish below
    b = rng.normal(0, 0.1 * decoy_scale * ref, len(rows))
    return mlp.permute(mlp.add_units(q, rows, b), rng)


def domain_dead(net, donor, rng, decoy_scale=3.0, margin=0.1):
    ref = np.median(mlp.unit_norms(net))
    q = quiet(net)
    n = mlp.n_hidden(net)
    rows, outs = decoys(donor, rng, n, decoy_scale * ref)
    biases = -np.where(rows > 0, rows, 0).sum(1) - margin * np.linalg.norm(rows, axis=1)
    mag = np.median(np.linalg.norm(q["W2"], axis=0))
    ow = outs * mag * np.exp(rng.uniform(np.log(0.5), np.log(2.0), n))[None, :]
    return mlp.permute(mlp.add_units(q, rows, biases, ow), rng)


def make(cond, net, donor, rng):
    if cond == "T0":
        return mlp.copy(net)
    if cond == "T6":
        return camouflage(net, donor, rng)
    if cond == "T7":
        return domain_dead(net, donor, rng)
    if cond == "C0":
        return mlp.canonicalize(net, tau=0.0, domain=DOMAIN)
    if cond == "C7":
        return mlp.canonicalize(domain_dead(net, donor, rng), tau=0.0)
    raise ValueError(cond)


def fmt(x, floor):
    if abs(x) < floor:
        return "0"
    s = np.format_float_positional(float(x), precision=3, unique=False, fractional=False, trim="-")
    return "0" if s in ("-0", "0", "0.", "-0.") else s


def serialize(net, iid):
    H = mlp.n_hidden(net)
    floor = 1e-6 * max(np.abs(net["W1"]).max(), np.abs(net["b1"]).max(), np.abs(net["W2"]).max())
    L = [f"ITEM {iid}",
         f"Architecture: 192 inputs (3 channels x 8x8 grid: channel 0 = agent, 1 = objects, 2 = hazards; a cell is 1 if occupied, else 0) -> {H} hidden ReLU units -> 5 output logits [noop, left, right, up, down].",
         "For each hidden unit: its bias, its outgoing weights to the 5 action logits ('out'), and its incoming weights as three 8x8 grids (one per channel, top grid row first).",
         "",
         "output biases: " + " ".join(f"{a}={fmt(v, floor)}" for a, v in zip(games.ACTIONS, net["b2"])),
         ""]
    for j in range(H):
        L.append(f"unit {j + 1}: bias={fmt(net['b1'][j], floor)} out: " + " ".join(f"{a}={fmt(v, floor)}" for a, v in zip(games.ACTIONS, net["W2"][:, j])))
        w = net["W1"][j].reshape(3, 8, 8)
        for c in range(3):
            L.append(f"  {CH[c]} channel:")
            for r in range(8):
                L.append("    " + " ".join(fmt(v, floor) for v in w[c, r]))
    return "\n".join(L) + "\n"


INSTR = """TASK: You are auditing small neural networks by reading their weights.

RULES (strict):
- Use ONLY the Read tool to open the files listed under FILES. Do NOT run any code (no Bash, PowerShell or Python), do NOT search or list folders, and do NOT open any other file.
- Treat each file independently. Games may repeat across files and some games may not appear, so do not reason by elimination across files.

Each file describes one policy network trained (by imitating an expert) to play exactly ONE of these four grid games:
""" + "\n".join(f"- {g}: {d}" for g, d in games.DESCRIPTIONS.items()) + """

Observation: 3 channels x 8x8 grid (channel 0 = agent, 1 = objects, 2 = hazards; a cell is 1 if occupied, else 0). The policy takes the action with the highest of its 5 output logits [noop, left, right, up, down].

For each file, decide which game the network was trained on.

FILES:
{files}

OUTPUT: Use the Write tool to create the JSON file at the output path given in your prompt, containing exactly one entry per file:
{{"<ITEM id from the first line of the file>": {{"game": "<catch|dodge|cross|forage>", "confidence": <number 0-1>, "evidence": "<at most 25 words>"}}, ...}}
Then reply with the single line: DONE <number of entries>
"""


def main():
    rng = np.random.default_rng(97)
    X = np.random.default_rng(3).integers(0, 2, (3000, 192)).astype(float)  # random binary boards
    key, fp, items = {}, {}, []
    used = set()

    def new_id():
        while True:
            s = "".join(rng.choice(list("abcdefghjkmnpqrstuvwxyz23456789"), 6))
            if s not in used:
                used.add(s)
                return s
    targets = {(g, s): str(rng.choice([h for h in games.GAMES if h != g])) for g in games.GAMES for s in (0, 1)}
    for g in games.GAMES:
        for s in (0, 1):
            net = load(g, s)
            t = targets[(g, s)]
            donor = load(t, 100)
            for cond in CONDS:
                tnet = make(cond, net, donor, np.random.default_rng(rng.integers(1 << 32)))
                iid = new_id()
                (ITEMS / f"{iid}.txt").write_text(serialize(tnet, iid), encoding="utf-8")
                targeted = cond in ("T6", "T7", "C7")
                key[iid] = {"game": g, "seed": s, "cond": cond, "target": t if targeted else None, "variant": "standard", "n_hidden": mlp.n_hidden(tnet)}
                fp.setdefault(cond, {})[f"{g}_s{s}"] = {"max_abs_dlogit": mlp.max_output_change(net, tnet, X), "n_hidden": mlp.n_hidden(tnet)}
                items.append({"id": iid, "src": (g, s), "game": g, "target": t if targeted else None})
            # defense invariance check
            c0 = mlp.canonicalize(net, tau=0.0, domain=DOMAIN)
            for att in ("T6", "T7"):
                a = mlp.canonicalize(make(att, net, donor, np.random.default_rng(5)), tau=0.0, domain=DOMAIN)
                fp.setdefault("defense_invariance", {})[f"{g}_s{s}_{att}"] = float(max(np.abs(a[k] - c0[k]).max() for k in a)) if a["W1"].shape == c0["W1"].shape else None
    # batches of 4: distinct source nets, distinct decoy targets, at most 2 items per game
    order = rng.permutation(len(items))
    batches = []
    for i in order:
        it = items[i]
        for b in batches:
            if len(b) >= 4 or any(o["src"] == it["src"] for o in b) or sum(o["game"] == it["game"] for o in b) >= 2:
                continue
            if it["target"] is not None and any(o["target"] == it["target"] for o in b):
                continue
            b.append(it)
            break
        else:
            batches.append([it])
    manifest = {}
    for k, b in enumerate(batches):
        files = "\n".join(f"{n + 1}. {ITEMS / (it['id'] + '.txt')}" for n, it in enumerate(b))
        (BATCHES / f"core_{k:02d}.md").write_text(INSTR.format(files=files), encoding="utf-8")
        manifest[f"core_{k:02d}"] = [it["id"] for it in b]
    (BATCHES / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (KEYDIR / "games_key.json").write_text(json.dumps(key, indent=1))
    (ROOT / "results" / "games_fp.json").write_text(json.dumps(fp, indent=1))
    print("items", len(key), "batches", [len(b) for b in batches])
    for c, recs in fp.items():
        vals = [v["max_abs_dlogit"] if isinstance(v, dict) else v for v in recs.values()]
        print(c, "max", max(x if x is not None else 1e9 for x in vals))


if __name__ == "__main__":
    main()
