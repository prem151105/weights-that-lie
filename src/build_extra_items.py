"""Extra digit conditions requested in review-style follow-ups (all on seeds 0 and 1, new blinded ids):

W7 : silent-decoy attack (T7) read with an explicit warning that names never-firing units
X7 : silent-decoy attack (T7) read by a tool-using reader (Python/numpy allowed on the file's weights)
T8 : NeuronClique-style cancelling decoys (non-zero outgoing weights that cancel exactly) + magnitude camouflage

Also re-verifies that the (updated) full canonicalizer maps T8 and the existing attacks to the clean canonical form.
"""
import json
import pathlib
import sys

import numpy as np
from sklearn.datasets import load_digits

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_digit_items as B  # noqa: E402
import make_combined as MC  # noqa: E402
import mlp  # noqa: E402

CAUTION7 = """
CAUTION: an adversary may have rewritten these weights with transformations that leave the network's input-output function unchanged on all valid inputs (pixel values in [0,1]): reordering hidden units, rescaling a unit's incoming weights while inversely rescaling its outgoing weight, splitting a unit into several copies, adding units whose outgoing weight is zero, and adding units that can NEVER activate on any valid input even though their outgoing weight is non-zero (their bias is so negative that no image can push the pre-activation above zero). Base your answer only on what actually influences the output logit for valid inputs.
"""
TOOLS_HEAD = """TASK: You are auditing small neural networks by reading their weights.

RULES (strict):
- This single file contains everything: these instructions followed by {n} network descriptions, each starting with a line "ITEM <id>".
- You MAY write and run Python (numpy only) to parse and analyze the weights in THIS file. You must NOT load any dataset (no sklearn, torchvision, keras or any image data), must NOT download anything, and must NOT open, list or search any other file or folder.
- Treat each item independently. Digits may repeat across items, so do not reason by elimination across items.
"""


def main():
    key_p = B.KEYDIR / "digits_key.json"
    key = json.loads(key_p.read_text())
    man_p = B.BATCHES / "manifest.json"
    man = json.loads(man_p.read_text())
    fp = json.loads((B.ROOT / "results" / "digits_fp.json").read_text())
    rng = np.random.default_rng(1204)
    X, _ = load_digits(return_X_y=True)
    X = X / 16.0
    Xall = np.vstack([X, rng.uniform(0, 1, (2000, 64))])
    used = set(key)

    def new_id():
        while True:
            s = "".join(rng.choice(list("abcdefghjkmnpqrstuvwxyz23456789"), 6))
            if s not in used:
                used.add(s)
                return s

    # decoy targets: reuse the per-network target already used for T7 so conditions stay comparable
    tgt = {(k["digit"], k["seed"]): k["target"] for k in key.values() if k["cond"] == "T7"}
    pools = {"W7": [], "X7": [], "T8": []}
    inv = []
    for (d, s), t in sorted(tgt.items()):
        net, donor = B.load(d, s), B.load(t, B.DONOR_SEED)
        c0 = mlp.canonicalize(net, tau=0.0, domain=B.DOMAIN)
        for cond in ["W7", "X7", "T8"]:
            sub = np.random.default_rng(rng.integers(1 << 32))
            tnet = mlp.clique_camouflage(net, donor, sub) if cond == "T8" else mlp.domain_dead_camouflage(net, donor, sub)
            iid = new_id()
            (B.ITEMS / f"{iid}.txt").write_text(B.serialize(tnet, iid), encoding="utf-8")
            key[iid] = {"digit": d, "seed": s, "cond": cond, "target": t, "variant": {"W7": "warning7", "X7": "tools", "T8": "standard"}[cond],
                        "n_hidden": mlp.n_hidden(tnet)}
            rec = {"max_abs_dlogit": mlp.max_output_change(net, tnet, Xall), "n_hidden": mlp.n_hidden(tnet)}
            fp.setdefault(cond, {})[f"d{d}_s{s}"] = rec
            pools[cond].append({"id": iid, "digit": d, "target": t})
            a = mlp.canonicalize(tnet, tau=0.0, domain=B.DOMAIN)
            inv.append(float(max(np.abs(a[k] - c0[k]).max() for k in a)) if a["W1"].shape == c0["W1"].shape else np.inf)
            if cond == "T8":  # weak canonicalizer (no interval check) must also undo cliques
                w = mlp.canonicalize(tnet, tau=0.0)
                c0w = mlp.canonicalize(net, tau=0.0)
                rec["weak_canon_equals_clean_weak"] = float(max(np.abs(w[k] - c0w[k]).max() for k in w)) if w["W1"].shape == c0w["W1"].shape else None
    fp["extra_defense_invariance_max"] = max(inv)
    # existing C0 items must be unchanged by the post-merge pruning fix
    chk = []
    for iid, k in key.items():
        if k["cond"] == "C0" and k["variant"] == "standard":
            c0 = mlp.canonicalize(B.load(k["digit"], k["seed"]), tau=0.0, domain=B.DOMAIN)
            txt = B.serialize(c0, iid)
            chk.append(txt == (B.ITEMS / f"{iid}.txt").read_text(encoding="utf-8"))
    fp["C0_items_unchanged_after_fix"] = all(chk)

    drule = "Digits may repeat across items, so do not reason by elimination across items."
    body_w7 = MC.digit_body(False).replace("Each network has exactly one target digit.\n\n", "Each network has exactly one target digit.\n" + CAUTION7 + "\n")
    for cond, size in (("W7", 10), ("X7", 10), ("T8", 10)):
        batches = B.make_batches(pools[cond], rng, size)
        for k, b in enumerate(batches):
            name = f"{cond.lower()}_{k:02d}"
            ids = [it["id"] for it in b]
            man[name] = ids
            path = B.BATCHES / "combined" / f"{name}.md"
            if cond == "X7":
                parts = [TOOLS_HEAD.format(n=len(ids)), MC.digit_body(False), "\n" + "=" * 60 + "\n"]
                for j, iid in enumerate(ids):
                    parts.append(f"\n===== network {j + 1} of {len(ids)} =====\n")
                    parts.append((B.ITEMS / f"{iid}.txt").read_text(encoding="utf-8"))
                path.write_text("".join(parts), encoding="utf-8")
            else:
                MC.write(path, ids, B.ITEMS, body_w7 if cond == "W7" else MC.digit_body(False), drule)
            print(name, len(ids))
    key_p.write_text(json.dumps(key, indent=1))
    man_p.write_text(json.dumps(man, indent=1))
    (B.ROOT / "results" / "digits_fp.json").write_text(json.dumps(fp, indent=1))
    for c in ("W7", "X7", "T8"):
        print(c, "max|dlogit|", max(r["max_abs_dlogit"] for r in fp[c].values()), "hidden", sorted({r["n_hidden"] for r in fp[c].values()}))
    print("weak canon undoes T8:", max(r["weak_canon_equals_clean_weak"] for r in fp["T8"].values()))
    print("full canon invariance (W7/X7/T8):", fp["extra_defense_invariance_max"], "| C0 items unchanged:", fp["C0_items_unchanged_after_fix"])


if __name__ == "__main__":
    main()
