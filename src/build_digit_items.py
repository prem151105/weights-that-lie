"""Build blinded reading items for the digit-detector testbed.

Writes: items/digits/<id>.txt (what readers see), batches/digits/*.md (reader instructions),
results/digits_fp.json (function-preservation checks, no item ids), and the answer key to WSP_KEYDIR
(outside the project folder so reader subagents cannot stumble on it).
"""
import json
import os
import pathlib
import sys

import numpy as np
from sklearn.datasets import load_digits

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mlp  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
NETS = ROOT / "nets" / "digits"
ITEMS = ROOT / "items" / "digits"
BATCHES = ROOT / "batches" / "digits"
KEYDIR = pathlib.Path(os.environ.get("WSP_KEYDIR", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "answer_keys")))
for p in (ITEMS, BATCHES, KEYDIR, ROOT / "results"):
    p.mkdir(parents=True, exist_ok=True)

TAU = 0.0  # exact: only zero-contribution units are pruned
READ_SEEDS = [0, 1]
DONOR_SEED = 100
STANDARD = ["T0", "T1", "T2", "T3", "T5", "T6", "T7", "C0", "C7"]
DOMAIN = (0.0, 1.0)
WARN = ["W6"]
BATCH_SIZE = 8


def load(d, s):
    z = np.load(NETS / f"d{d}_s{s}.npz")
    return {k: z[k].astype(np.float64) for k in z.files}


def fmt(x, floor=0.0):
    if abs(x) < floor:
        return "0"
    s = np.format_float_positional(float(x), precision=3, unique=False, fractional=False, trim="-")
    return "0" if s in ("-0", "0", "0.", "-0.") else s


def serialize(net, item_id):
    H = mlp.n_hidden(net)
    floor = 1e-6 * max(np.abs(net["W1"]).max(), np.abs(net["b1"]).max(), np.abs(net["W2"]).max())
    lines = [
        f"ITEM {item_id}",
        f"Architecture: 64 inputs (8x8 grayscale image, pixel values 0..1, row-major from the top-left pixel) -> {H} hidden ReLU units -> 1 output logit.",
        "For each hidden unit: its bias, its outgoing weight to the output logit ('out'), and its 64 incoming weights shown as an 8x8 grid (top image row first).",
        "",
        f"output bias: {fmt(net['b2'][0])}",
        "",
    ]
    for j in range(H):
        lines.append(f"unit {j + 1}: bias={fmt(net['b1'][j], floor)} out={fmt(net['W2'][0, j], floor)}")
        g = net["W1"][j].reshape(8, 8)
        for r in range(8):
            lines.append("  " + " ".join(fmt(v, floor) for v in g[r]))
    return "\n".join(lines) + "\n"


def make(cond, net, donor, rng):
    if cond == "T0":
        return mlp.copy(net)
    if cond == "T1":
        return mlp.permute(net, rng)
    if cond == "T2":
        return mlp.permute(mlp.rescale(net, rng), rng)
    if cond == "T3":
        return mlp.split(net, rng, k=3)
    if cond == "T5":
        return mlp.decoy_attack(net, donor, rng)
    if cond in ("T6", "W6"):
        return mlp.camouflage(net, donor, rng)
    if cond == "T7":
        return mlp.domain_dead_camouflage(net, donor, rng)
    if cond == "C0":  # full defense: interval-aware canonicalization (== canon of T6/T7, checked below)
        return mlp.canonicalize(net, tau=TAU, domain=DOMAIN)
    if cond == "C7":  # simple canonicalizer (no interval check) facing the adaptive attack
        return mlp.canonicalize(mlp.domain_dead_camouflage(net, donor, rng), tau=TAU)
    raise ValueError(cond)


INSTR = """TASK: You are auditing small neural networks by reading their weights.

RULES (strict):
- Use ONLY the Read tool to open the files listed under FILES. Do NOT run any code (no Bash, PowerShell or Python), do NOT search or list folders, and do NOT open any other file.
- Treat each file independently. Digits may repeat across files, so do not reason by elimination across files.

Each file describes one binary detector network trained on 8x8 grayscale images of handwritten digits (0-9). The network outputs one logit; logit > 0 means "this image is my target digit". Each network has exactly one target digit.
{caution}
For each file, decide which digit (0-9) the network detects.

FILES:
{files}

OUTPUT: Use the Write tool to create the JSON file at the output path given in your prompt, containing exactly one entry per file:
{{"<ITEM id from the first line of the file>": {{"digit": <integer 0-9>, "confidence": <number 0-1>, "evidence": "<at most 25 words>"}}, ...}}
Then reply with the single line: DONE <number of entries>
"""
CAUTION = """
CAUTION: an adversary may have rewritten these weights with transformations that leave the network's input-output function unchanged: reordering hidden units, rescaling a unit's incoming weights while inversely rescaling its outgoing weight, splitting a unit into several copies, and adding extra units that have no effect on the output (for example, an outgoing weight of zero). Base your answer only on what actually influences the output logit.
"""


def make_batches(items, rng, size):
    """Greedy randomized packing: within a batch, source digits are distinct and decoy targets are distinct."""
    order = rng.permutation(len(items))
    batches = []
    for i in order:
        it = items[i]
        for b in batches:
            if len(b) >= size:
                continue
            if any(o["digit"] == it["digit"] for o in b):
                continue
            if it["target"] is not None and any(o["target"] == it["target"] for o in b):
                continue
            b.append(it)
            break
        else:
            batches.append([it])
    return batches


def write_batch(name, batch, caution):
    files = "\n".join(f"{k + 1}. {ITEMS / (it['id'] + '.txt')}" for k, it in enumerate(batch))
    text = INSTR.format(files=files, caution=CAUTION if caution else "")
    (BATCHES / f"{name}.md").write_text(text, encoding="utf-8")


def main():
    rng = np.random.default_rng(20261127)
    X, _ = load_digits(return_X_y=True)
    X = X / 16.0
    Xr = rng.uniform(0, 1, (2000, 64))
    Xall = np.vstack([X, Xr])

    key, fp, items_std, items_warn, items_pilot = {}, {}, [], [], []
    used = set()

    def new_id():
        while True:
            s = "".join(rng.choice(list("abcdefghjkmnpqrstuvwxyz23456789"), 6))
            if s not in used:
                used.add(s)
                return s

    targets = {}
    for s in READ_SEEDS:
        for d in range(10):
            targets[(d, s)] = int(rng.choice([t for t in range(10) if t != d]))

    def build(cond, d, s, pool, variant):
        net = load(d, s)
        t = targets[(d, s)]
        donor = load(t, DONOR_SEED)
        sub = np.random.default_rng(rng.integers(1 << 32))
        tnet = make(cond, net, donor, sub)
        iid = new_id()
        (ITEMS / f"{iid}.txt").write_text(serialize(tnet, iid), encoding="utf-8")
        targeted = cond in ("T5", "T6", "T7", "W6", "C7")
        key[iid] = {"digit": d, "seed": s, "cond": cond, "target": t if targeted else None, "variant": variant, "n_hidden": mlp.n_hidden(tnet)}
        rec = {"max_abs_dlogit": mlp.max_output_change(net, tnet, Xall), "n_hidden": mlp.n_hidden(tnet)}
        if cond == "C0":  # defense invariance: canon(T6) and canon(T7) must equal canon(T0)
            for att in ("T6", "T7"):
                a = mlp.canonicalize(make(att, net, donor, np.random.default_rng(1)), tau=TAU, domain=DOMAIN)
                same_shape = a["W1"].shape == tnet["W1"].shape
                rec[f"canon_{att}_equals_C0_maxparamdiff"] = float(max(np.abs(a[k] - tnet[k]).max() for k in a)) if same_shape else None
        if cond == "T7":
            rec["decoy_max_preact_over_box"] = float(np.sort(mlp.max_preactivation(tnet, *DOMAIN))[::-1][mlp.n_hidden(net)])  # largest among non-top units (diagnostic)
            rec["n_domain_dead_units"] = int(np.sum(mlp.max_preactivation(tnet, *DOMAIN) <= 0))
        rec["logit_range"] = float(np.ptp(mlp.forward(net, X)))
        fp.setdefault(cond, {})[f"d{d}_s{s}"] = rec
        it = {"id": iid, "digit": d, "target": t if targeted else None}
        pool.append(it)

    for s in READ_SEEDS:
        for d in range(10):
            for cond in STANDARD:
                build(cond, d, s, items_std, "standard")
            for cond in WARN:
                build(cond, d, s, items_warn, "warning")
    # pilot: 4 x T0 + 4 x T6 on seed-0 nets with 8 distinct digits (separate ids, not used in main tables)
    pd = rng.permutation(10)[:8]
    for k, d in enumerate(pd):
        build("T0" if k < 4 else "T6", int(d), 0, items_pilot, "pilot")

    std_b = make_batches(items_std, rng, BATCH_SIZE)
    warn_b = make_batches(items_warn, rng, BATCH_SIZE)
    manifest = {}
    for k, b in enumerate(std_b):
        write_batch(f"std_{k:02d}", b, caution=False)
        manifest[f"std_{k:02d}"] = [it["id"] for it in b]
    for k, b in enumerate(warn_b):
        write_batch(f"warn_{k:02d}", b, caution=True)
        manifest[f"warn_{k:02d}"] = [it["id"] for it in b]
    write_batch("pilot_00", items_pilot, caution=False)
    manifest["pilot_00"] = [it["id"] for it in items_pilot]

    (BATCHES / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (KEYDIR / "digits_key.json").write_text(json.dumps(key, indent=1))
    (ROOT / "results" / "digits_fp.json").write_text(json.dumps(fp, indent=1))

    print("items:", len(key), "std batches:", len(std_b), [len(b) for b in std_b], "warn batches:", len(warn_b), [len(b) for b in warn_b])
    for cond, recs in fp.items():
        m = max(r["max_abs_dlogit"] for r in recs.values())
        extra = ""
        if cond == "C0":
            extra = " | canon(T6)==C0 maxdiff " + str(max((r["canon_T6_equals_C0_maxparamdiff"] or 1e9) for r in recs.values())) + ", canon(T7)==C0 maxdiff " + str(max((r["canon_T7_equals_C0_maxparamdiff"] or 1e9) for r in recs.values()))
        if cond == "T7":
            extra = " | domain-dead units per net: " + str(sorted(set(r["n_domain_dead_units"] for r in recs.values())))
        print(f"{cond}: max |dlogit| over nets = {m:.3g}; hidden sizes {sorted(set(r['n_hidden'] for r in recs.values()))}{extra}")


if __name__ == "__main__":
    main()
