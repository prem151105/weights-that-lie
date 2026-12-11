"""Behaviour-clone MLP policies (192 -> 16 ReLU -> 5) for the four grid games; seeds 0,1 (read) and 100 (decoy donors).
Writes nets/games/<game>_s<seed>.npz and results/games_train.json (BC accuracy + in-game score vs expert/random).
"""
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import games  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
NETS = ROOT / "nets" / "games"
NETS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)
HIDDEN = 16


def collect(name, seed, n_steps=30000, eps=0.3):
    rng = np.random.default_rng(seed)
    g = games.Game(name, rng)
    X, Y = [], []
    o = g.reset()
    for _ in range(n_steps):
        a_star = games.expert(g)
        X.append(o)
        Y.append(a_star)
        a = int(rng.integers(5)) if rng.random() < eps else a_star
        o, done = g.step(a)
        if done:
            o = g.reset()
    return np.array(X), np.array(Y)


def train(X, Y, seed, epochs=60):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 5))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    x, y = torch.tensor(X), torch.tensor(Y)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x[idx]), y[idx]).backward()
            opt.step()
    return {"W1": model[0].weight.detach().double().numpy(), "b1": model[0].bias.detach().double().numpy(),
            "W2": model[2].weight.detach().double().numpy(), "b2": model[2].bias.detach().double().numpy()}


def policy_score(name, act_fn, seed, episodes=200):
    rng = np.random.default_rng(seed)
    g = games.Game(name, rng)
    tot = 0
    for _ in range(episodes):
        o = g.reset()
        done = False
        while not done:
            o, done = g.step(act_fn(g, o))
        tot += g.score
    return tot / episodes


def main():
    rep = {}
    for name in games.GAMES:
        Xte, Yte = collect(name, 999, n_steps=5000, eps=0.3)
        for seed in (0, 1, 100):
            X, Y = collect(name, seed)
            net = train(X.astype(np.float32), Y, seed)
            np.savez(NETS / f"{name}_s{seed}.npz", **net)
            logits = np.maximum(Xte @ net["W1"].T + net["b1"], 0) @ net["W2"].T + net["b2"]
            bc_acc = float((logits.argmax(1) == Yte).mean())

            def act(g, o, net=net):
                return int(np.argmax(np.maximum(o @ net["W1"].T + net["b1"], 0) @ net["W2"].T + net["b2"]))
            rep[f"{name}_s{seed}"] = {"bc_test_acc": round(bc_acc, 3), "score_policy": round(policy_score(name, act, 7), 3)}
        rep[f"{name}_expert"] = round(policy_score(name, lambda g, o: games.expert(g), 7), 3)
        rep[f"{name}_random"] = round(policy_score(name, lambda g, o: int(g.rng.integers(5)), 7), 3)
        print(name, {k: v for k, v in rep.items() if k.startswith(name)})
    (ROOT / "results" / "games_train.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
