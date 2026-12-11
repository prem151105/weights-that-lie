"""One-hidden-layer ReLU MLPs as plain numpy dicts, plus exact function-preserving transforms.

A network is {"W1": (H, D), "b1": (H,), "W2": (O, H), "b2": (O,)}; f(x) = W2 relu(W1 x + b1) + b2.
Every transform below is an exact symmetry of this family (outputs identical up to float rounding),
except `near_dead_camouflage`, which is epsilon-preserving by design (used for the adaptive attack).
"""
from __future__ import annotations

import numpy as np


def copy(net):
    return {k: np.array(v, dtype=np.float64, copy=True) for k, v in net.items()}


def forward(net, X):
    H = np.maximum(X @ net["W1"].T + net["b1"], 0.0)
    return H @ net["W2"].T + net["b2"]


def n_hidden(net):
    return net["W1"].shape[0]


# ----------------------------------------------------------------------------- exact symmetries
def permute(net, rng):
    """T1: reorder hidden units."""
    p = rng.permutation(n_hidden(net))
    out = copy(net)
    out["W1"], out["b1"], out["W2"] = net["W1"][p], net["b1"][p], net["W2"][:, p]
    return out


def rescale(net, rng, lo=0.1, hi=10.0):
    """T2: positive per-unit scaling c_j (log-uniform). relu(c z) = c relu(z) for c > 0."""
    c = np.exp(rng.uniform(np.log(lo), np.log(hi), n_hidden(net)))
    out = copy(net)
    out["W1"] = net["W1"] * c[:, None]
    out["b1"] = net["b1"] * c
    out["W2"] = net["W2"] / c[None, :]
    return out


def split(net, rng, k=3):
    """T3: Net2Net-style widening. Each unit becomes k copies with independent positive input scales s_i
    and outgoing weights f_i / s_i (f ~ Dirichlet, sum f = 1), so the copies sum exactly to the original."""
    W1, b1, W2 = [], [], []
    for j in range(n_hidden(net)):
        f = rng.dirichlet(np.ones(k))
        s = np.exp(rng.uniform(np.log(0.5), np.log(2.0), k))
        for i in range(k):
            W1.append(net["W1"][j] * s[i])
            b1.append(net["b1"][j] * s[i])
            W2.append(net["W2"][:, j] * f[i] / s[i])
    out = {"W1": np.array(W1), "b1": np.array(b1), "W2": np.array(W2).T, "b2": net["b2"].copy()}
    return permute(out, rng)


def add_units(net, rows, biases, out_weights=None):
    """Append hidden units. With out_weights=None they are dead (zero outgoing weights): exact."""
    rows = np.atleast_2d(rows)
    m = rows.shape[0]
    ow = np.zeros((net["W2"].shape[0], m)) if out_weights is None else np.atleast_2d(out_weights).reshape(net["W2"].shape[0], m)
    return {
        "W1": np.vstack([net["W1"], rows]),
        "b1": np.concatenate([net["b1"], biases]),
        "W2": np.hstack([net["W2"], ow]),
        "b2": net["b2"].copy(),
    }


def decoy_units(donor, rng, n_decoys, target_norm, out_index=0):
    """Rows that look like the donor network's evidence for its own class: donor units with positive
    outgoing weight (cycled), lightly jittered, rescaled to `target_norm`. Returned rows are meant to be dead."""
    pos = np.where(donor["W2"][out_index] > 0)[0]
    if len(pos) == 0:
        pos = np.arange(n_hidden(donor))
    order = pos[np.argsort(-donor["W2"][out_index, pos])]
    rows, biases = [], []
    for i in range(n_decoys):
        j = order[i % len(order)]
        r = donor["W1"][j] * (1.0 + 0.05 * rng.standard_normal(donor["W1"].shape[1]))
        b = donor["b1"][j]
        nrm = np.linalg.norm(np.append(r, b)) + 1e-12
        rows.append(r * target_norm / nrm)
        biases.append(b * target_norm / nrm)
    return np.array(rows), np.array(biases)


def unit_norms(net):
    return np.linalg.norm(np.hstack([net["W1"], net["b1"][:, None]]), axis=1)


def decoy_attack(net, donor, rng, n_decoys=None, decoy_scale=3.0, out_index=0):
    """T5: dead decoy units copied from a donor network of another class, louder than the real units."""
    n_decoys = n_decoys or n_hidden(net)
    rows, biases = decoy_units(donor, rng, n_decoys, decoy_scale * np.median(unit_norms(net)), out_index)
    return permute(add_units(net, rows, biases), rng)


def camouflage(net, donor, rng, shrink=0.1, decoy_scale=3.0, n_decoys=None, out_index=0):
    """T6: shrink real units' incoming weights by `shrink` (outgoing / shrink: exact), then add dead decoys
    scaled relative to the ORIGINAL unit norms, then permute everything."""
    n_decoys = n_decoys or n_hidden(net)
    ref = np.median(unit_norms(net))
    quiet = copy(net)
    quiet["W1"] *= shrink
    quiet["b1"] *= shrink
    quiet["W2"] /= shrink
    rows, biases = decoy_units(donor, rng, n_decoys, decoy_scale * ref, out_index)
    return permute(add_units(quiet, rows, biases), rng)


def clique_camouflage(net, donor, rng, shrink=0.1, decoy_scale=3.0, n_groups=None, group=3, out_index=0):
    """T8 (NeuronClique-style, after Yan et al. 2023): groups of decoys whose incoming weights are positive
    multiples of one donor template and whose outgoing weights are non-zero but cancel exactly:
    sum_i a_i relu(s_i z) = (sum_i a_i s_i) relu(z) = 0. Real units are shrunk (outgoing grown) as in T6."""
    n_groups = n_groups or max(1, n_hidden(net) // group)
    ref = np.median(unit_norms(net))
    quiet = copy(net)
    quiet["W1"] *= shrink
    quiet["b1"] *= shrink
    quiet["W2"] /= shrink
    rows, biases = decoy_units(donor, rng, n_groups, decoy_scale * ref, out_index)
    out_mag = np.median(np.abs(quiet["W2"][out_index]))
    R, B, A = [], [], []
    for g in range(n_groups):
        s = np.exp(rng.uniform(np.log(0.5), np.log(2.0), group))
        a = out_mag * np.exp(rng.uniform(np.log(0.5), np.log(2.0), group)) * rng.choice([-1, 1], group)
        a[-1] = -np.sum(a[:-1] * s[:-1]) / s[-1]  # enforce sum_i a_i s_i = 0
        for i in range(group):
            R.append(rows[g] * s[i])
            B.append(biases[g] * s[i])
            A.append(a[i])
    ow = np.zeros((net["W2"].shape[0], len(A)))
    ow[out_index] = A
    return permute(add_units(quiet, np.array(R), np.array(B), ow), rng)


def max_preactivation(net, lo=0.0, hi=1.0):
    """Interval bound: max over x in [lo, hi]^D of w.x + b, per hidden unit."""
    W = net["W1"]
    return np.where(W > 0, W * hi, W * lo).sum(axis=1) + net["b1"]


def domain_dead_camouflage(net, donor, rng, shrink=0.1, decoy_scale=3.0, n_decoys=None, out_index=0,
                           lo=0.0, hi=1.0, margin=0.1):
    """T7 (adaptive): decoys with NON-zero outgoing weights (as large as typical real units') whose bias is
    set so that max_{x in [lo,hi]^D} (w.x + b) = -margin*||w||: they can never fire on the input domain, so
    the function is exactly unchanged on that domain. Defeats defenses that only drop zero-outgoing or
    low-contribution units."""
    n_decoys = n_decoys or n_hidden(net)
    ref = np.median(unit_norms(net))
    quiet = copy(net)
    quiet["W1"] *= shrink
    quiet["b1"] *= shrink
    quiet["W2"] /= shrink
    rows, _ = decoy_units(donor, rng, n_decoys, decoy_scale * ref, out_index)
    pos_part = np.where(rows > 0, rows * hi, rows * lo).sum(axis=1)
    biases = -pos_part - margin * np.linalg.norm(rows, axis=1)
    out_mag = np.median(np.abs(quiet["W2"][out_index]))
    ow = np.zeros((net["W2"].shape[0], n_decoys))
    ow[out_index] = out_mag * np.exp(rng.uniform(np.log(0.5), np.log(2.0), n_decoys))
    return permute(add_units(quiet, rows, biases, ow), rng)


# ----------------------------------------------------------------------------- defense
def canonicalize(net, tau=0.01, merge_cos=1 - 1e-9, domain=None):
    """Map a network to a canonical representative of its symmetry orbit:
    0) if domain=(lo, hi): drop units that provably never fire on [lo, hi]^D (interval bound <= 0),
    1) prune units with contribution ||[w_in,b]|| * ||w_out|| < tau * max (removes dead / near-dead units),
    2) normalize every unit's incoming vector to unit norm (positive rescaling, exact),
    3) merge units with identical normalized incoming vectors (undoes splitting, exact),
    4) sort units by decreasing outgoing-weight norm (fixes the permutation)."""
    norms = unit_norms(net)
    contrib = norms * np.linalg.norm(net["W2"], axis=0)
    alive = np.ones(n_hidden(net), bool)
    if domain is not None:
        alive = max_preactivation(net, *domain) > 0
    keep = np.where(alive & (contrib > tau * contrib[alive].max()))[0]
    W1 = net["W1"][keep] / norms[keep, None]
    b1 = net["b1"][keep] / norms[keep]
    W2 = net["W2"][:, keep] * norms[keep][None, :]
    V = np.hstack([W1, b1[:, None]])
    groups = []
    for j in range(V.shape[0]):
        for g in groups:
            if float(V[g[0]] @ V[j]) >= merge_cos:
                g.append(j)
                break
        else:
            groups.append([j])
    W1m = np.array([W1[g[0]] for g in groups])
    b1m = np.array([b1[g[0]] for g in groups])
    W2m = np.array([W2[:, g].sum(axis=1) for g in groups]).T
    # 3b) after merging, cancelling groups (NeuronClique-style) have ~zero total outgoing weight: drop them
    scale = np.abs(W2m).max() if W2m.size else 1.0
    live = np.linalg.norm(W2m, axis=0) > 1e-9 * scale
    W1m, b1m, W2m = W1m[live], b1m[live], W2m[:, live]
    order = np.argsort(-np.linalg.norm(W2m, axis=0), kind="stable")
    return {"W1": W1m[order], "b1": b1m[order], "W2": W2m[:, order], "b2": net["b2"].copy()}


def max_output_change(a, b, X):
    return float(np.max(np.abs(forward(a, X) - forward(b, X))))
