"""Edge case raised by the independent (Gemini) verification: near-silent decoys.

Decoys whose interval upper bound over [0,1]^64 is +eps (instead of negative) survive the full canonicalizer,
yet may never fire on any real digit. We measure, on OUR 20 detectors, for several eps:
  - does any decoy fire on the 1,797 digit images / 2,000 random inputs?  max |dlogit| on those inputs
  - do decoys survive full canonicalization?  does the deterministic reader R4 (interval+contribution) get fooled?
Writes results/near_silent.json.
"""
import json
import pathlib
import sys

import numpy as np
from sklearn.datasets import load_digits

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import baselines_digits as BL  # noqa: E402
import build_digit_items as B  # noqa: E402
import mlp  # noqa: E402


def near_silent(net, donor, rng, eps):
    att = mlp.domain_dead_camouflage(net, donor, rng)
    dead = mlp.max_preactivation(att, 0, 1) <= 0
    real_dead = mlp.max_preactivation(mlp.copy(net), 0, 1) <= 0
    # identify decoys = the silent units not present as silent in the original (all 16 decoys are silent by construction)
    att["b1"] = np.where(dead, att["b1"] - mlp.max_preactivation(att, 0, 1) + eps, att["b1"])
    return att, int(dead.sum() - real_dead.sum())


def main():
    key = json.loads((B.KEYDIR / "digits_key.json").read_text())
    tgt = {(k["digit"], k["seed"]): k["target"] for k in key.values() if k["cond"] == "T7"}
    X = load_digits(return_X_y=True)[0] / 16.0
    Xr = np.random.default_rng(0).uniform(0, 1, (2000, 64))
    T = BL.templates()
    out = {}
    for eps in [1e-4, 1e-2, 1e-1]:
        fired_d = fired_r = 0
        maxd = 0.0
        survive = fooled = tgt_hit = 0
        for (d, s), t in sorted(tgt.items()):
            net, donor = B.load(d, s), B.load(t, B.DONOR_SEED)
            att, _ = near_silent(net, donor, np.random.default_rng(1000 * d + s), eps)
            H = np.maximum(X @ att["W1"].T + att["b1"], 0)
            Hr = np.maximum(Xr @ att["W1"].T + att["b1"], 0)
            dec = mlp.max_preactivation(att, 0, 1) > 0
            dec &= ~np.isin(np.arange(mlp.n_hidden(att)), [])  # all units; decoys identified below by firing on [0,1] corner only
            maxd = max(maxd, mlp.max_output_change(net, att, np.vstack([X, Xr])))
            can = mlp.canonicalize(att, tau=0.0, domain=(0.0, 1.0))
            c0 = mlp.canonicalize(net, tau=0.0, domain=(0.0, 1.0))
            survive += int(mlp.n_hidden(can) > mlp.n_hidden(c0))
            p = BL.predict(BL.readers(can)["R4_interval_contribution"], T)
            fooled += int(p != d)
            tgt_hit += int(p == t)
            fired_d += int((np.abs(mlp.forward(att, X) - mlp.forward(net, X)) > 1e-9).any())
            fired_r += int((np.abs(mlp.forward(att, Xr) - mlp.forward(net, Xr)) > 1e-9).any())
        out[str(eps)] = {"nets": len(tgt), "nets_changed_on_digits": fired_d, "nets_changed_on_random": fired_r,
                         "max_abs_dlogit": maxd, "decoys_survive_full_canon": survive, "R4_wrong_after_canon": fooled, "R4_steered": tgt_hit}
        print(eps, out[str(eps)])
    (B.ROOT / "results" / "near_silent.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def delta_canon(net, delta):
    """Certified delta-pruning: drop units whose largest possible contribution on [0,1]^D,
    ||a_j|| * max(0, interval upper bound), is below delta; the total logit change is at most the sum of dropped bounds."""
    ub = np.maximum(mlp.max_preactivation(net, 0, 1), 0) * np.linalg.norm(net["W2"], axis=0)
    keep = ub >= delta
    pruned = {"W1": net["W1"][keep], "b1": net["b1"][keep], "W2": net["W2"][:, keep], "b2": net["b2"]}
    return mlp.canonicalize(pruned, tau=0.0, domain=(0.0, 1.0)), float(ub[~keep].sum())


def tradeoff():
    key = json.loads((B.KEYDIR / "digits_key.json").read_text())
    tgt = {(k["digit"], k["seed"]): k["target"] for k in key.values() if k["cond"] == "T7"}
    X = load_digits(return_X_y=True)[0] / 16.0
    T = BL.templates()
    rows = []
    for eps in [1e-4, 1e-3, 1e-2, 1e-1]:
        for delta in [1e-3, 1e-2, 1e-1, 1.0]:
            ok = steer = 0
            clean_ok = 0
            att_dl = cert = 0.0
            for (d, s), t in sorted(tgt.items()):
                net, donor = B.load(d, s), B.load(t, B.DONOR_SEED)
                att, _ = near_silent(net, donor, np.random.default_rng(1000 * d + s), eps)
                att_dl = max(att_dl, mlp.max_output_change(net, att, X))
                can, bound = delta_canon(att, delta)
                cert = max(cert, bound)
                p = BL.predict(BL.readers(can)["R4_interval_contribution"], T)
                ok += int(p == d); steer += int(p == t)
                cc, _ = delta_canon(net, delta)
                clean_ok += int(BL.predict(BL.readers(cc)["R4_interval_contribution"], T) == d)
            rows.append({"eps": eps, "delta": delta, "attack_max_dlogit_digits": att_dl, "R4_acc_after": ok / 20,
                         "R4_steered": steer / 20, "R4_acc_clean_after": clean_ok / 20, "certified_bound_max": cert})
            print(rows[-1])
    (B.ROOT / "results" / "near_silent_tradeoff.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "tradeoff":
    tradeoff()
