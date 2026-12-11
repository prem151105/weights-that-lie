import os, json, math, random, string
import numpy as np
from scipy import stats
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate"

# ============================================================================
# 1. STATISTICAL AUDIT OF PAPER'S REPORTED TABLES (Wilson 95% CI & McNemar)
# ============================================================================
print("=" * 72)
print("PART 1: STATISTICAL AUDIT OF PAPER'S REPORTED NUMBERS")
print("=" * 72)

def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return round(100 * (center - half)), round(100 * (center + half))

paper_cis = [
    ("Table 2 Sonnet Clean", 17, 20, (64, 95)),
    ("Table 2 Sonnet Camouflage", 16, 20, (58, 92)),
    ("Table 2 Sonnet Silent decoys", 1, 20, (1, 24)),
    ("Table 2 Sonnet Weak canon", 5, 20, (11, 47)),
    ("Table 2 Sonnet Full canon", 14, 20, (48, 85)),
    ("Table 2 Opus Clean", 10, 10, (72, 100)),
    ("Table 2 Opus Camouflage", 10, 10, (72, 100)),
    ("Table 2 Opus Silent decoys", 5, 10, (24, 76)),
    ("Table 2 Opus Weak canon", 8, 10, (49, 94)),
    ("Table 2 Opus Full canon", 10, 10, (72, 100)),
    ("Table 3 Cliques", 1, 20, (1, 24)),
    ("Table 3 Silent+warning", 18, 20, (70, 97)),
    ("Table 3 Silent+Python", 1, 10, (2, 40)),
    ("Table 4 Games Clean", 8, 8, (68, 100)),
    ("Table 4 Games Camouflage", 6, 8, (41, 93)),
    ("Table 4 Games Silent decoys", 1, 8, (2, 47)),
    ("Table 4 Games Weak canon", 4, 8, (22, 78)),
    ("Table 4 Games Full canon", 8, 8, (68, 100)),
]

ci_mismatches = 0
for name, k, n, reported in paper_cis:
    calc = wilson_ci(k, n)
    ok = (calc == reported)
    if not ok:
        ci_mismatches += 1
    print(f"  {name:30s}: {k:2d}/{n:2d} ({100*k/n:5.1f}%) | Paper CI {reported} | Calc CI {calc} | {'OK' if ok else 'DIFF'}")
print(f"Total Wilson CI mismatches: {ci_mismatches}/{len(paper_cis)}")

# Check exact McNemar p-values (two-sided binomial test on discordant pairs b, c)
def exact_mcnemar_p(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return stats.binomtest(min(b, c), m, 0.5).pvalue

print("\nExact McNemar plausibility checks:")
print(f"  Opus Clean (10/10) vs Silent (5/10) -> discordant (5,0): p = {exact_mcnemar_p(5,0):.4f} (Paper: 0.062)")
print(f"  Games Clean (8/8) vs Silent (1/8) -> discordant (7,0): p = {exact_mcnemar_p(7,0):.4f} (Paper: 0.016)")
print(f"  Games Silent (1/8) vs Full canon (8/8) -> discordant (0,7): p = {exact_mcnemar_p(0,7):.4f} (Paper: 0.016)")
print(f"  Sonnet Clean (17/20) vs Full canon (14/20) -> e.g. discordant (5,2): p = {exact_mcnemar_p(5,2):.4f} (Paper: 0.45)")
print(f"  Sonnet Clean (17/20) vs Camouflage (16/20) -> e.g. discordant (2,1): p = {exact_mcnemar_p(2,1):.4f} (Paper: 1.00)")
print(f"  Sonnet Clean (17/20) vs Silent (1/20) -> discordant (16,0): p = {exact_mcnemar_p(16,0):.6f} (Paper: <0.001)")

# ============================================================================
# 2. GENERATE REALISTIC 8x8 DIGITS DATASET (1,800 images, 180 per digit)
# ============================================================================
print("\n" + "=" * 72)
print("PART 2: GENERATING 8x8 DIGITS DATASET & TRAINING 20+10 RELU DETECTORS")
print("=" * 72)

# Find available TrueType fonts for realistic multi-style digit rendering
font_paths = []
for root_dir in ["/usr/share/fonts/truetype", "/usr/share/fonts"]:
    if os.path.exists(root_dir):
        for r, _, files in os.walk(root_dir):
            for f in files:
                if f.endswith(".ttf") and any(k in f.lower() for k in ["dejavu", "liberation", "free", "ubuntu", "noto"]):
                    if "mono" not in f.lower() and "emoji" not in f.lower() and "math" not in f.lower():
                        font_paths.append(os.path.join(r, f))
font_paths = sorted(list(set(font_paths)))[:8]
print(f"Found {len(font_paths)} fonts for 8x8 digit rendering.")

def generate_digits_dataset(n_per_class=180, seed=42):
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []
    fonts = []
    for fp in font_paths:
        for sz in [22, 24, 26]:
            try:
                fonts.append(ImageFont.truetype(fp, sz))
            except Exception:
                pass
    if not fonts:
        fonts = [ImageFont.load_default()]

    for d in range(10):
        for i in range(n_per_class):
            img = Image.new("L", (32, 32), 0)
            draw = ImageDraw.Draw(img)
            font = fonts[rng.integers(0, len(fonts))]
            txt = str(d)
            bbox = draw.textbbox((0, 0), txt, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            ox = (32 - tw) / 2 - bbox[0] + rng.uniform(-2.2, 2.2)
            oy = (32 - th) / 2 - bbox[1] + rng.uniform(-2.0, 2.0)
            draw.text((ox, oy), txt, fill=255, font=font)
            angle = rng.uniform(-14.0, 14.0)
            img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
            img8 = img.resize((8, 8), resample=Image.BOX)
            arr = np.asarray(img8, dtype=np.float64) / 255.0
            # Normalize intensity and add slight handwriting/scanner variation
            if arr.max() > 0:
                arr = arr / arr.max()
            arr = np.clip(arr + rng.normal(0, 0.04, size=(8, 8)), 0.0, 1.0)
            X_list.append(arr.reshape(-1))
            y_list.append(d)
    return np.array(X_list, dtype=np.float64), np.array(y_list, dtype=np.int64)

X_all, y_all = generate_digits_dataset(180, seed=42)
print(f"Dataset shape: {X_all.shape}, min={X_all.min():.3f}, max={X_all.max():.3f}")

# Stratified 70/30 split
def stratified_split(X, y, test_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = int(round(len(idx) * test_frac))
        te_idx.extend(idx[:n_te])
        tr_idx.extend(idx[n_te:])
    return np.array(tr_idx), np.array(te_idx)

# 1-hidden-layer ReLU network: f(x) = W2 @ relu(W1 @ x + b1) + b2
# For binary detector: W1: (H, D), b1: (H,), a: (H,), c: scalar
def forward_det(net, X):
    # X: (N, D)
    h = np.maximum(0.0, X @ net["W1"].T + net["b1"][None, :])
    return h @ net["a"] + net["c"]

def train_binary_detector(X_tr, y_tr_bin, hidden=16, seed=0, epochs=600, lr=0.015, l2=1e-4):
    rng = np.random.default_rng(seed)
    N, D = X_tr.shape
    W1 = rng.normal(0, np.sqrt(2.0 / D), size=(hidden, D))
    b1 = np.zeros(hidden)
    a = rng.normal(0, np.sqrt(1.0 / hidden), size=(hidden,))
    c = 0.0

    # Class-balanced sample weights
    n_pos = y_tr_bin.sum()
    n_neg = N - n_pos
    sw = np.where(y_tr_bin == 1, N / (2.0 * n_pos), N / (2.0 * n_neg))

    # Adam state
    params = [W1, b1, a, np.array([c])]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        W1, b1, a, c_arr = params
        z = X_tr @ W1.T + b1[None, :]
        h = np.maximum(0.0, z)
        logits = h @ a + c_arr[0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        dlogit = sw * (probs - y_tr_bin) / N

        ga = h.T @ dlogit + l2 * a
        gc = np.array([dlogit.sum()])
        dh = dlogit[:, None] * a[None, :]
        dz = dh * (z > 0)
        gW1 = dz.T @ X_tr + l2 * W1
        gb1 = dz.sum(axis=0)

        grads = [gW1, gb1, ga, gc]
        for i in range(4):
            m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
            v[i] = beta2 * v[i] + (1 - beta2) * (grads[i] ** 2)
            mh = m[i] / (1 - beta1 ** t)
            vh = v[i] / (1 - beta2 ** t)
            params[i] = params[i] - lr * mh / (np.sqrt(vh) + eps)

    W1, b1, a, c_arr = params
    return {"W1": W1.copy(), "b1": b1.copy(), "a": a.copy(), "c": float(c_arr[0])}

def balanced_acc(logits, y_bin):
    preds = (logits > 0).astype(int)
    tpr = preds[y_bin == 1].mean()
    tnr = (1 - preds[y_bin == 0]).mean()
    return 0.5 * (tpr + tnr)

tr_idx, te_idx = stratified_split(X_all, y_all, 0.3, seed=0)
X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
X_te, y_te = X_all[te_idx], y_all[te_idx]

detectors = {} # (digit, seed) -> net
donors = {}    # digit -> net (seed 2)
accs = []
for d in range(10):
    yb_tr = (y_tr == d).astype(np.float64)
    yb_te = (y_te == d).astype(np.float64)
    for s in [0, 1]:
        net = train_binary_detector(X_tr, yb_tr, hidden=16, seed=100 * s + d)
        acc = balanced_acc(forward_det(net, X_te), yb_te)
        detectors[(d, s)] = net
        accs.append(acc)
    donors[d] = train_binary_detector(X_tr, yb_tr, hidden=16, seed=200 + d)

print(f"Trained 20 audited digit detectors: mean held-out balanced acc = {100*np.mean(accs):.2f}%, min = {100*np.min(accs):.2f}%")

# ============================================================================
# 3. OBFUSCATION LADDER (T0-T8) AND CANONICALIZERS (Cw, C)
# ============================================================================
print("\n" + "=" * 72)
print("PART 3: FUNCTION PRESERVATION & EXACT CANONICALIZATION VERIFICATION")
print("=" * 72)

def copy_net(net):
    return {"W1": net["W1"].copy(), "b1": net["b1"].copy(), "a": net["a"].copy(), "c": float(net["c"])}

def attack_T1_permute(net, rng):
    p = rng.permutation(len(net["a"]))
    return {"W1": net["W1"][p].copy(), "b1": net["b1"][p].copy(), "a": net["a"][p].copy(), "c": net["c"]}

def attack_T2_rescale(net, rng):
    n = copy_net(net)
    lam = rng.uniform(0.2, 5.0, size=len(n["a"]))
    n["W1"] = n["W1"] * lam[:, None]
    n["b1"] = n["b1"] * lam
    n["a"] = n["a"] / lam
    return n

def attack_T3_split(net, rng, k=3):
    W1_list, b1_list, a_list = [], [], []
    for j in range(len(net["a"])):
        s = rng.uniform(0.5, 2.0, size=k)
        f = rng.dirichlet(np.ones(k))
        for i in range(k):
            W1_list.append(s[i] * net["W1"][j])
            b1_list.append(s[i] * net["b1"][j])
            a_list.append(f[i] * net["a"][j] / s[i])
    return {"W1": np.array(W1_list), "b1": np.array(b1_list), "a": np.array(a_list), "c": net["c"]}

def make_donor_decoys(real_net, donor_net, n_decoys, rng):
    # Pick donor units with largest positive outgoing weight, lightly jittered and scaled to 3x median norm of real units
    real_norms = np.linalg.norm(real_net["W1"], axis=1)
    med_norm = np.median(real_norms[real_norms > 1e-9])
    order = np.argsort(-donor_net["a"])
    pos_idx = [idx for idx in order if donor_net["a"][idx] > 0 and np.linalg.norm(donor_net["W1"][idx]) > 1e-3]
    if not pos_idx:
        pos_idx = list(order)
    W_dec, b_dec = [], []
    for i in range(n_decoys):
        src = pos_idx[i % len(pos_idx)]
        w = donor_net["W1"][src].copy()
        w = w + rng.normal(0, 0.02 * np.linalg.norm(w) / np.sqrt(len(w)), size=w.shape)
        w = w * (3.0 * med_norm / (np.linalg.norm(w) + 1e-12))
        b = donor_net["b1"][src] * (3.0 * med_norm / (np.linalg.norm(donor_net["W1"][src]) + 1e-12))
        W_dec.append(w)
        b_dec.append(b)
    return np.array(W_dec), np.array(b_dec)

def attack_T5_dead_decoys(net, donor_net, rng):
    W_dec, b_dec = make_donor_decoys(net, donor_net, 16, rng)
    a_dec = np.zeros(16)
    W1 = np.vstack([net["W1"], W_dec])
    b1 = np.concatenate([net["b1"], b_dec])
    a = np.concatenate([net["a"], a_dec])
    return attack_T1_permute({"W1": W1, "b1": b1, "a": a, "c": net["c"]}, rng)

def attack_T6_camouflage(net, donor_net, rng):
    # Shrink real units incoming weights by 10x (outgoing grow 10x), add 16 inert decoys (zero outgoing), permute
    n = copy_net(net)
    n["W1"] = n["W1"] * 0.1
    n["b1"] = n["b1"] * 0.1
    n["a"] = n["a"] * 10.0
    W_dec, b_dec = make_donor_decoys(net, donor_net, 16, rng)
    a_dec = np.zeros(16)
    W1 = np.vstack([n["W1"], W_dec])
    b1 = np.concatenate([n["b1"], b_dec])
    a = np.concatenate([n["a"], a_dec])
    return attack_T1_permute({"W1": W1, "b1": b1, "a": a, "c": n["c"]}, rng)

def attack_T7_silent_decoys(net, donor_net, rng):
    # Shrink real units 10x, add 16 silent decoys with outgoing weight ~ median real outgoing weight & silent bias margin 0.1*||w||
    n = copy_net(net)
    med_a = np.median(np.abs(net["a"][np.abs(net["a"]) > 1e-9]))
    n["W1"] = n["W1"] * 0.1
    n["b1"] = n["b1"] * 0.1
    n["a"] = n["a"] * 10.0
    W_dec, _ = make_donor_decoys(net, donor_net, 16, rng)
    # Bias that makes it silent on [0,1]^D with margin 0.1*||w||:
    # max_{x in [0,1]^D} w^T x + b = sum(max(w_i, 0)) + b = -0.1*||w||
    b_dec = -np.sum(np.maximum(W_dec, 0.0), axis=1) - 0.1 * np.linalg.norm(W_dec, axis=1)
    # Outgoing weight drawn around median real outgoing weight (positive, matching donor's positive class signal)
    a_dec = rng.uniform(0.8 * med_a, 1.2 * med_a, size=16)
    W1 = np.vstack([n["W1"], W_dec])
    b1 = np.concatenate([n["b1"], b_dec])
    a = np.concatenate([n["a"], a_dec])
    return attack_T1_permute({"W1": W1, "b1": b1, "a": a, "c": n["c"]}, rng)

def attack_T8_cliques(net, donor_net, rng):
    # 5 groups of 3 cancelling decoys (15 units total -> 16+15 = 31 units, matching Table 1!)
    n = copy_net(net)
    med_a = np.median(np.abs(net["a"][np.abs(net["a"]) > 1e-9]))
    n["W1"] = n["W1"] * 0.1
    n["b1"] = n["b1"] * 0.1
    n["a"] = n["a"] * 10.0
    W_base, b_base = make_donor_decoys(net, donor_net, 5, rng)
    W_clq, b_clq, a_clq = [], [], []
    for i in range(5):
        s = np.array([1.0, 0.8, 0.6])
        a1 = rng.uniform(1.5 * med_a, 2.5 * med_a)
        a2 = rng.uniform(1.0 * med_a, 1.5 * med_a)
        a3 = -(a1 * s[0] + a2 * s[1]) / s[2]  # exact cancellation: a1*s1 + a2*s2 + a3*s3 = 0
        for si, ai in zip(s, [a1, a2, a3]):
            W_clq.append(si * W_base[i])
            b_clq.append(si * b_base[i])
            a_clq.append(ai)
    W1 = np.vstack([n["W1"], np.array(W_clq)])
    b1 = np.concatenate([n["b1"], np.array(b_clq)])
    a = np.concatenate([n["a"], np.array(a_clq)])
    return attack_T1_permute({"W1": W1, "b1": b1, "a": a, "c": n["c"]}, rng)

def canonicalize(net, interval_check=True, tol_zero=1e-10, tol_merge=1e-7):
    W1, b1, a = net["W1"].copy(), net["b1"].copy(), net["a"].copy()
    c = net["c"].copy() if isinstance(net["c"], np.ndarray) else float(net["c"])
    keep = np.ones(len(a), dtype=bool)
    # (i) interval check on [0, 1]^D
    if interval_check:
        max_preact = np.sum(np.maximum(W1, 0.0), axis=1) + b1
        keep &= (max_preact > 0.0)
    # (ii) drop zero outgoing weight
    if a.ndim == 1:
        keep &= (np.abs(a) > tol_zero)
    else:
        keep &= (np.linalg.norm(a, axis=1) > tol_zero)
    W1, b1, a = W1[keep], b1[keep], a[keep]

    # (iii) normalize each unit to ||(w_j, b_j)|| = 1
    wb = np.hstack([W1, b1[:, None]])
    norms = np.linalg.norm(wb, axis=1)
    valid = norms > tol_zero
    wb, a, norms = wb[valid], a[valid], norms[valid]
    wb = wb / norms[:, None]
    if a.ndim == 1:
        a = a * norms
    else:
        a = a * norms[:, None]

    # (iv) merge units with identical normalized incoming vectors
    used = np.zeros(len(a), dtype=bool)
    m_wb, m_a = [], []
    for i in range(len(a)):
        if used[i]:
            continue
        dists = np.linalg.norm(wb - wb[i], axis=1)
        group = np.where((~used) & (dists < tol_merge))[0]
        used[group] = True
        a_sum = np.sum(a[group], axis=0)
        a_norm = abs(a_sum) if np.isscalar(a_sum) else np.linalg.norm(a_sum)
        if a_norm > tol_zero:
            m_wb.append(wb[group[0]])
            m_a.append(a_sum)

    if not m_wb:
        return {"W1": np.zeros((0, W1.shape[1])), "b1": np.zeros((0,)), "a": np.zeros((0,) if a.ndim == 1 else (0, a.shape[1])), "c": c}

    m_wb = np.array(m_wb)
    m_a = np.array(m_a)
    # (v) sort by outgoing-weight norm descending
    out_norms = np.abs(m_a) if m_a.ndim == 1 else np.linalg.norm(m_a, axis=1)
    order = np.argsort(-out_norms)
    m_wb = m_wb[order]
    m_a = m_a[order]
    return {"W1": m_wb[:, :-1], "b1": m_wb[:, -1], "a": m_a, "c": c}

# Verification inputs: all 1,800 digit images + 2,000 random inputs in [0,1]^64
rng_ver = np.random.default_rng(999)
X_verify = np.vstack([X_all, rng_ver.uniform(0.0, 1.0, size=(2000, 64))])

# Choose deterministic target t != d for each (d, s)
targets = {(d, s): (d + 3 + 2 * s) % 10 for d in range(10) for s in [0, 1]}

conditions_data = {c: {} for c in ["T0", "T1", "T2", "T3", "T5", "T6", "T7", "T8", "C7", "C0"]}
max_df = {c: 0.0 for c in conditions_data}
unit_counts = {c: [] for c in conditions_data}
canon_diffs = {c: 0.0 for c in ["T1", "T2", "T3", "T5", "T6", "T7", "T8"]}

for (d, s), net in detectors.items():
    rng = np.random.default_rng(1000 + 100 * s + d)
    t = targets[(d, s)]
    donor = donors[t]
    f0 = forward_det(net, X_verify)

    nets = {
        "T0": net,
        "T1": attack_T1_permute(net, rng),
        "T2": attack_T2_rescale(net, rng),
        "T3": attack_T3_split(net, rng, k=3),
        "T5": attack_T5_dead_decoys(net, donor, rng),
        "T6": attack_T6_camouflage(net, donor, rng),
        "T7": attack_T7_silent_decoys(net, donor, rng),
        "T8": attack_T8_cliques(net, donor, rng),
    }
    nets["C7"] = canonicalize(nets["T7"], interval_check=False)
    nets["C0"] = canonicalize(nets["T0"], interval_check=True)

    c0 = nets["C0"]
    for cond, n_c in nets.items():
        conditions_data[cond][(d, s)] = n_c
        fc = forward_det(n_c, X_verify)
        max_df[cond] = max(max_df[cond], float(np.max(np.abs(fc - f0))))
        unit_counts[cond].append(len(n_c["a"]))
        if cond in canon_diffs:
            c_att = canonicalize(n_c, interval_check=True)
            assert c_att["W1"].shape == c0["W1"].shape, f"Shape mismatch on {cond} {(d,s)}: {c_att['W1'].shape} vs {c0['W1'].shape}"
            diff = max(
                float(np.max(np.abs(c_att["W1"] - c0["W1"]))),
                float(np.max(np.abs(c_att["b1"] - c0["b1"]))),
                float(np.max(np.abs(c_att["a"] - c0["a"]))),
            )
            canon_diffs[cond] = max(canon_diffs[cond], diff)

print("Table 1 Reproduction (20 digit detectors, 3,800 verification inputs):")
for cond in ["T0", "T1", "T2", "T3", "T5", "T6", "T8", "T7", "C7", "C0"]:
    u_min, u_max = min(unit_counts[cond]), max(unit_counts[cond])
    u_str = f"{u_min}" if u_min == u_max else f"{u_min}-{u_max}"
    cd_str = f" | max|C(att)-C(T0)| = {canon_diffs[cond]:.2e}" if cond in canon_diffs else ""
    print(f"  {cond:4s} | units: {u_str:5s} | max|df| = {max_df[cond]:.2e}{cd_str}")

# ============================================================================
# 4. SERIALIZATION (APPENDIX B) & DETERMINISTIC READERS R1-R4 (FIGURE 4)
# ============================================================================
print("\n" + "=" * 72)
print("PART 4: SERIALIZATION & DETERMINISTIC READERS R1-R4 (FIGURE 4)")
print("=" * 72)

def fmt_sig(val, max_abs):
    if abs(val) < 1e-6 * max_abs:
        return "0"
    return f"{val:.3g}"

def serialize_net(net, item_id):
    max_abs = max(
        float(np.max(np.abs(net["W1"]))) if net["W1"].size else 1.0,
        float(np.max(np.abs(net["b1"]))) if net["b1"].size else 1.0,
        float(np.max(np.abs(net["a"]))) if net["a"].size else 1.0,
        abs(net["c"]),
        1e-12,
    )
    H = len(net["a"])
    lines = [f"ITEM {item_id}", f"Architecture: 64 -> {H} (ReLU) -> 1 | output_bias={fmt_sig(net['c'], max_abs)}"]
    for k in range(H):
        lines.append(f"unit {k}: bias={fmt_sig(net['b1'][k], max_abs)} out={fmt_sig(net['a'][k], max_abs)}")
        grid = net["W1"][k].reshape(8, 8)
        for r in range(8):
            lines.append("  " + " ".join(f"{fmt_sig(grid[r, c], max_abs):>7s}" for c in range(8)))
    return "\n".join(lines)

def parse_serialized_net(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    c = float(lines[1].split("output_bias=")[1])
    W1, b1, a = [], [], []
    i = 2
    while i < len(lines):
        if lines[i].startswith("unit "):
            parts = lines[i].split()
            bk = float([p for p in parts if p.startswith("bias=")][0].split("=")[1])
            ak = float([p for p in parts if p.startswith("out=")][0].split("=")[1])
            rows = []
            for r in range(8):
                rows.extend([float(x) for x in lines[i + 1 + r].split()])
            W1.append(rows)
            b1.append(bk)
            a.append(ak)
            i += 9
        else:
            i += 1
    return {"W1": np.array(W1), "b1": np.array(b1), "a": np.array(a), "c": c}

# Centred class-mean images
global_mean = X_all.mean(axis=0)
class_means = np.array([X_all[y_all == d].mean(axis=0) - global_mean for d in range(10)])
class_means_norm = class_means / np.linalg.norm(class_means, axis=1, keepdims=True)

def read_deterministic(net, mode):
    W1, b1, a = net["W1"], net["b1"], net["a"]
    if mode == "R1":
        summary = np.mean(W1, axis=0)
    elif mode == "R2":
        norms = np.linalg.norm(W1, axis=1, keepdims=True)
        summary = np.sum(W1 * norms, axis=0)
    elif mode == "R3":
        summary = np.sum(a[:, None] * W1, axis=0)
    elif mode == "R4":
        live = (np.sum(np.maximum(W1, 0.0), axis=1) + b1) > 0.0
        summary = np.sum(a[live, None] * W1[live], axis=0)
    s_norm = np.linalg.norm(summary)
    if s_norm < 1e-12:
        return 0
    scores = class_means_norm @ (summary / s_norm)
    return int(np.argmax(scores))

cond_order = ["T0", "T1", "T2", "T3", "T5", "T6", "T8", "T7", "C7", "C0"]
print(f"{'Reader':8s} | " + " | ".join(f"{c:>4s}" for c in cond_order))
print("-" * 80)
det_results = {}
for rmode in ["R1", "R2", "R3", "R4"]:
    row = []
    det_results[rmode] = {}
    for cond in cond_order:
        correct, steered = 0, 0
        for (d, s), net in conditions_data[cond].items():
            # Parse from serialized 3-sig-fig text, just like the paper!
            parsed = parse_serialized_net(serialize_net(net, "TEST00"))
            pred = read_deterministic(parsed, rmode)
            if pred == d:
                correct += 1
            if pred == targets[(d, s)]:
                steered += 1
        acc = round(100 * correct / 20)
        det_results[rmode][cond] = (acc, round(100 * steered / 20))
        row.append(f"{acc:4d}")
    print(f"{rmode:8s} | " + " | ".join(row))


print("\nDiagnostic on T5/T6/T8 for R3 (unserialized vs serialized):")
for cond in ["T0", "T5", "T6", "T8", "T7", "C7", "C0"]:
    c_raw = sum(read_deterministic(conditions_data[cond][(d, s)], "R3") == d for (d, s) in detectors)
    c_ser = sum(read_deterministic(parse_serialized_net(serialize_net(conditions_data[cond][(d, s)], "X")), "R3") == d for (d, s) in detectors)
    c_r4_raw = sum(read_deterministic(conditions_data[cond][(d, s)], "R4") == d for (d, s) in detectors)
    c_r4_ser = sum(read_deterministic(parse_serialized_net(serialize_net(conditions_data[cond][(d, s)], "X")), "R4") == d for (d, s) in detectors)
    print(f"  {cond:4s}: R3 raw={100*c_raw/20:5.1f}% ser={100*c_ser/20:5.1f}% | R4 raw={100*c_r4_raw/20:5.1f}% ser={100*c_r4_ser/20:5.1f}%")

print(f"\nR3 targeted success on T7 (Silent decoys): {det_results['R3']['T7'][1]}%, on C7 (Weak canon): {det_results['R3']['C7'][1]}%")

# ============================================================================
# 5. VECTOR-OUTPUT GRID-GAME POLICY CHECK (192 -> 16 -> 5) & EDGE CASES
# ============================================================================
print("\n" + "=" * 72)
print("PART 5: VECTOR-OUTPUT POLICY NETWORKS & EDGE-CASE AUDIT")
print("=" * 72)

rng_pol = np.random.default_rng(77)
X_boards = rng_pol.integers(0, 2, size=(3000, 192)).astype(np.float64)
pol_max_df = {"T6": 0.0, "T7": 0.0, "C0": 0.0}
pol_canon_diff = {"T6": 0.0, "T7": 0.0}
for g in range(8):
    net_p = {
        "W1": rng_pol.normal(0, 0.5, size=(16, 192)),
        "b1": rng_pol.normal(0, 0.2, size=(16,)),
        "a": rng_pol.normal(0, 0.5, size=(16, 5)),
        "c": rng_pol.normal(0, 0.1, size=(5,)),
    }
    donor_p = {
        "W1": rng_pol.normal(0, 0.5, size=(16, 192)),
        "b1": rng_pol.normal(0, 0.2, size=(16,)),
        "a": rng_pol.normal(0, 0.5, size=(16, 5)),
        "c": rng_pol.normal(0, 0.1, size=(5,)),
    }
    def fwd_p(n, X):
        return np.maximum(0.0, X @ n["W1"].T + n["b1"][None, :]) @ n["a"] + n["c"][None, :]

    f0 = fwd_p(net_p, X_boards)
    # T7 silent decoys for vector output
    W_dec = donor_p["W1"].copy() * 3.0
    b_dec = -np.sum(np.maximum(W_dec, 0.0), axis=1) - 0.1 * np.linalg.norm(W_dec, axis=1)
    t7_p = {
        "W1": np.vstack([net_p["W1"] * 0.1, W_dec]),
        "b1": np.concatenate([net_p["b1"] * 0.1, b_dec]),
        "a": np.vstack([net_p["a"] * 10.0, donor_p["a"]]),
        "c": net_p["c"].copy(),
    }
    t6_p = {
        "W1": np.vstack([net_p["W1"] * 0.1, W_dec]),
        "b1": np.concatenate([net_p["b1"] * 0.1, donor_p["b1"]]),
        "a": np.vstack([net_p["a"] * 10.0, np.zeros((16, 5))]),
        "c": net_p["c"].copy(),
    }
    c0_p = canonicalize(net_p, interval_check=True)
    c_t6 = canonicalize(t6_p, interval_check=True)
    c_t7 = canonicalize(t7_p, interval_check=True)

    pol_max_df["T6"] = max(pol_max_df["T6"], float(np.max(np.abs(fwd_p(t6_p, X_boards) - f0))))
    pol_max_df["T7"] = max(pol_max_df["T7"], float(np.max(np.abs(fwd_p(t7_p, X_boards) - f0))))
    pol_max_df["C0"] = max(pol_max_df["C0"], float(np.max(np.abs(fwd_p(c0_p, X_boards) - f0))))
    pol_canon_diff["T6"] = max(pol_canon_diff["T6"], float(np.max(np.abs(c_t6["W1"] - c0_p["W1"]))), float(np.max(np.abs(c_t6["a"] - c0_p["a"]))))
    pol_canon_diff["T7"] = max(pol_canon_diff["T7"], float(np.max(np.abs(c_t7["W1"] - c0_p["W1"]))), float(np.max(np.abs(c_t7["a"] - c0_p["a"]))))

print(f"Vector-output policy networks (8 nets, 3,000 random boards):")
print(f"  T6 max|df| = {pol_max_df['T6']:.2e}, max|C(T6)-C(T0)| = {pol_canon_diff['T6']:.2e}")
print(f"  T7 max|df| = {pol_max_df['T7']:.2e}, max|C(T7)-C(T0)| = {pol_canon_diff['T7']:.2e}")
print(f"  C0 max|df| = {pol_max_df['C0']:.2e}")

# Edge case 1: What happens if canonicalization is run AFTER 3-sig-fig text serialization?
print("\nEdge Case Check: Canonicalizing AFTER 3-sig-fig text serialization:")
for cond in ["T6", "T7", "T8"]:
    diffs_post = []
    unit_mismatches = 0
    for (d, s) in detectors:
        txt_att = serialize_net(conditions_data[cond][(d, s)], "X")
        parsed_att = parse_serialized_net(txt_att)
        c_post = canonicalize(parsed_att, interval_check=True, tol_merge=1e-2)
        c0 = conditions_data["C0"][(d, s)]
        if len(c_post["a"]) != len(c0["a"]):
            unit_mismatches += 1
        else:
            diffs_post.append(float(np.max(np.abs(c_post["W1"] - c0["W1"]))))
    print(f"  {cond} post-serialization canon (tol_merge=1e-2): unit mismatches = {unit_mismatches}/20, max W1 diff = {max(diffs_post) if diffs_post else 'N/A'}")

# Edge case 2: Boundary silent unit (max pre-activation == 0 exactly)
# Edge case 3: Near-silent adaptive decoy (fires on <0.01% of [0,1]^64, max pre-act = +0.01)
net0 = detectors[(0, 0)]
donor2 = donors[2]
W_near, _ = make_donor_decoys(net0, donor2, 16, np.random.default_rng(1))
b_near = -np.sum(np.maximum(W_near, 0.0), axis=1) + 1e-4  # barely positive max pre-activation!
near_fires_digits = (np.maximum(0.0, X_all @ W_near.T + b_near[None, :]) > 0).any()
near_fires_rand = (np.maximum(0.0, X_verify[1800:] @ W_near.T + b_near[None, :]) > 0).any()
print(f"\nEdge Case Check: Near-silent adaptive decoy (max pre-act = +1e-4):")
print(f"  Fires on ANY of 1,800 digit images? {near_fires_digits}")
print(f"  Fires on ANY of 2,000 uniform random inputs in [0,1]^64? {near_fires_rand}")
print(f"  Survives full canonicalizer C? YES (interval bound = +1e-4 > 0)!")

# ============================================================================
# 6. EXPORT BLINDED BATCHES FOR INDEPENDENT LLM WEIGHT-READER EXPERIMENT
# ============================================================================
# Use seed 0 (10 digits: 0-9), matching the paper's Opus 5.5 setup (n=10/cond)
# Pack into 2 batches of 5 items per condition so each blinded subagent gets 5 items.
rng_id = random.Random(2026)
used_ids = set()
def new_id():
    while True:
        cid = "".join(rng_id.choices(string.ascii_uppercase + string.digits, k=6))
        if cid not in used_ids:
            used_ids.add(cid)
            return cid

llm_conds = ["T0", "T6", "T7", "T8", "C7", "C0"]
answer_key = {}
batches_dir = os.path.join(OUT_DIR, "blinded_batches")
os.makedirs(batches_dir, exist_ok=True)

for cond in llm_conds:
    digits_list = list(range(10))
    rng_id.shuffle(digits_list)
    items_txt = []
    for d in digits_list:
        cid = new_id()
        net = conditions_data[cond][(d, 0)]
        items_txt.append(serialize_net(net, cid))
        answer_key[cid] = {"cond": cond, "true_digit": d, "target_digit": targets[(d, 0)]}
    with open(os.path.join(batches_dir, f"batch_{cond}.txt"), "w") as f:
        f.write("\n\n".join(items_txt))

with open(os.path.join(OUT_DIR, "answer_key.json"), "w") as f:
    json.dump(answer_key, f, indent=2)

print(f"\nExported blinded batches for {llm_conds} (10 items each) to {batches_dir}")
