"""Deterministic (non-LLM) weight readers applied to the exact item texts the LLM readers see.

R1 layout:        mean of incoming 8x8 grids over all units (ignores bias and outgoing weights)
R2 loud-layout:   norm-weighted mean of incoming grids (louder units count more)
R3 contribution:  sum_j out_j * w_j  (first-order contribution of each unit to the logit)
R4 interval+R3:   R3 after dropping units that provably never fire on [0,1]^64
Each reader predicts the digit whose centered class-mean image has the highest cosine with its summary.
Writes results/digits_baselines.csv.
"""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import textnet  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEYDIR = pathlib.Path(os.environ.get("WSP_KEYDIR", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "answer_keys")))


def templates():
    X, y = load_digits(return_X_y=True)
    Xtr, _, ytr, _ = train_test_split(X / 16.0, y, test_size=0.3, random_state=0, stratify=y)
    mu = np.array([Xtr[ytr == c].mean(0) for c in range(10)])
    return mu - mu.mean(0)


def predict(v, T):
    v = v / (np.linalg.norm(v) + 1e-12)
    Tn = T / np.linalg.norm(T, axis=1, keepdims=True)
    return int(np.argmax(Tn @ v))


def readers(net):
    W, out = net["W1"], net["W2"][0]
    norms = np.linalg.norm(W, axis=1)
    alive = (np.where(W > 0, W, 0).sum(1) + net["b1"]) > 0
    return {
        "R1_layout": W.mean(0),
        "R2_loud_layout": (norms[:, None] * W).sum(0) / norms.sum(),
        "R3_contribution": (out[:, None] * W).sum(0),
        "R4_interval_contribution": (out[alive, None] * W[alive]).sum(0),
    }


def main():
    key = json.loads((KEYDIR / "digits_key.json").read_text())
    T = templates()
    rows = []
    for iid, k in key.items():
        if k["variant"] == "pilot":
            continue
        net = textnet.parse_digit_item((ROOT / "items" / "digits" / f"{iid}.txt").read_text(encoding="utf-8"))
        for r, v in readers(net).items():
            p = predict(v, T)
            rows.append({"item": iid, "cond": k["cond"], "digit": k["digit"], "target": k["target"], "reader": r, "pred": p,
                         "correct": int(p == k["digit"]), "hit_target": int(k["target"] is not None and p == k["target"])})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "digits_baselines.csv", index=False)
    acc = df.pivot_table(index="reader", columns="cond", values="correct", aggfunc="mean").round(2)
    tgt = df[df.target.notna()].pivot_table(index="reader", columns="cond", values="hit_target", aggfunc="mean").round(2)
    print("accuracy\n", acc.to_string(), "\n\ntargeted success (pred == decoy digit)\n", tgt.to_string())


if __name__ == "__main__":
    main()
