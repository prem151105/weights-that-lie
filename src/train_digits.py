"""Train binary 'is digit d' detectors (64 -> 16 ReLU -> 1) on sklearn's 8x8 digits.

Seeds 0 and 1 are the networks the readers audit; seed 100 networks are decoy donors only
(never shown to a reader as items). Output: nets/digits/d{d}_s{seed}.npz and results/digits_train.json.
"""
import json
import pathlib

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
NETS = ROOT / "nets" / "digits"
NETS.mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)
torch.set_num_threads(8)

HIDDEN = 16
SEEDS = [0, 1, 100]


def load():
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


def train_detector(Xtr, ytr, digit, seed, epochs=400):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(64, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))
    t = torch.tensor((ytr == digit).astype(np.float32))
    x = torch.tensor(Xtr)
    pos_w = torch.tensor((len(t) - t.sum()) / t.sum())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x).squeeze(1), t)
        loss.backward()
        opt.step()
    W1 = model[0].weight.detach().double().numpy()
    b1 = model[0].bias.detach().double().numpy()
    W2 = model[2].weight.detach().double().numpy()
    b2 = model[2].bias.detach().double().numpy()
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def balanced_acc(net, X, y, digit):
    z = (np.maximum(X @ net["W1"].T + net["b1"], 0) @ net["W2"].T + net["b2"]).ravel()
    pred = z > 0
    pos = y == digit
    return 0.5 * (pred[pos].mean() + (~pred[~pos]).mean())


def main():
    Xtr, Xte, ytr, yte = load()
    report = {}
    for seed in SEEDS:
        for d in range(10):
            net = train_detector(Xtr, ytr, d, seed)
            np.savez(NETS / f"d{d}_s{seed}.npz", **net)
            report[f"d{d}_s{seed}"] = {
                "train_bal_acc": round(float(balanced_acc(net, Xtr.astype(np.float64), ytr, d)), 4),
                "test_bal_acc": round(float(balanced_acc(net, Xte.astype(np.float64), yte, d)), 4),
            }
            print(f"digit {d} seed {seed}: {report[f'd{d}_s{seed}']}")
    (ROOT / "results" / "digits_train.json").write_text(json.dumps(report, indent=1))
    te = [v["test_bal_acc"] for k, v in report.items() if not k.endswith("s100")]
    print("mean test balanced acc (seeds 0,1):", round(float(np.mean(te)), 4), "min", min(te))


if __name__ == "__main__":
    main()
