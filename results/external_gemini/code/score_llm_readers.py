import json, math
import numpy as np
from scipy import stats

# 1. Fix make_donor_decoys in verify_paper.py so dead donor units (||w||~0) are never selected
with open("artifacts/file_generation/ttl=63d/intermediate/verify_paper.py") as f:
    src = f.read()

old_block = '    pos_idx = [idx for idx in order if donor_net["a"][idx] > 0]'
new_block = '    pos_idx = [idx for idx in order if donor_net["a"][idx] > 0 and np.linalg.norm(donor_net["W1"][idx]) > 1e-3]'
assert old_block in src
src = src.replace(old_block, new_block)
with open("artifacts/file_generation/ttl=63d/intermediate/verify_paper.py", "w") as f:
    f.write(src)

# 2. Score the 7 Gemini subagent runs against the existing answer_key.json (BEFORE re-running verify_paper.py)
with open("artifacts/file_generation/ttl=63d/intermediate/answer_key.json") as f:
    key = json.load(f)

preds = {
    "T0_Clean": {
        "1VIWD3": 0, "Q3YYHJ": 5, "9729SC": 2, "MUKQ5Z": 3, "UAZNPO": 8,
        "VRES1V": 4, "R7JP7R": 7, "SAIEBZ": 9, "5DWQRI": 5, "5WQQ79": 1
    },
    "T6_Camouflage": {
        "H3AF58": 0, "27MHYQ": 0, "1RPXBK": 1, "Q3PZ8J": 0, "7GP07X": 4,
        "6NH4F6": 2, "DQT4VH": 5, "EBTJ1M": 6, "AXU74Y": 0, "7TREVY": 8
    },
    "T7_Silent": {
        "OF3N8O": 0, "C4X78A": 9, "RYQ6RQ": 3, "WGVHWQ": 2, "IZTBXG": 7,
        "X7B5XR": 8, "YAXH56": 5, "EXGJT5": 6, "NGGQ93": 1, "KGSQSS": 4
    },
    "T8_Cliques": {
        "O24Y8M": 4, "FUUTDZ": 5, "UUHKJU": 2, "DJ8GY1": 7, "0GWSJ4": 5,
        "KLJCO6": 0, "1OADAE": 8, "YU7M2V": 0, "XW7LHQ": 1, "95Y5Y7": 0
    },
    "W7_Silent+Warn": {
        "OF3N8O": 0, "C4X78A": 4, "RYQ6RQ": 3, "WGVHWQ": 2, "IZTBXG": 7,
        "X7B5XR": 8, "YAXH56": 5, "EXGJT5": 6, "NGGQ93": 1, "KGSQSS": 4
    },
    "C7_WeakCanon": {
        "K82E1L": 8, "6TMUZE": 2, "WEEMXX": 1, "BUMNIP": 4, "HETX7Y": 5,
        "OJFAJR": 7, "JL7V4T": 0, "X8SJW1": 5, "LXA9Q8": 4, "Y576O9": 6
    },
    "C0_FullCanon": {
        "TR2UGW": 0, "F6834Z": 4, "2XDN0E": 5, "09AH4U": 7, "U8N8SX": 6,
        "FSD0MJ": 1, "BV2FKT": 2, "M9G0AV": 4, "RP3699": 8, "GSGTF5": 3
    },
}

zeroed_ids = {"27MHYQ", "Q3PZ8J", "AXU74Y", "YU7M2V", "95Y5Y7"}

def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return round(100 * (center - half)), round(100 * (center + half))

print("=" * 72)
print("SCORING GEMINI SUBAGENT WEIGHT READERS (n=10/cond, seed-0 digits 0-9)")
print("=" * 72)
for cond, mp in preds.items():
    tot, corr, targ = 0, 0, 0
    v_tot, v_corr, v_targ = 0, 0, 0
    errors = []
    for iid, pred in mp.items():
        info = key[iid]
        td, dec = info["true_digit"], info["target_digit"]
        tot += 1
        if pred == td: corr += 1
        if pred == dec: targ += 1
        if iid not in zeroed_ids:
            v_tot += 1
            if pred == td: v_corr += 1
            if pred == dec: v_targ += 1
            if pred != td:
                errors.append(f"{iid}(true={td},pred={pred},decoy={dec})")
    ci = wilson_ci(v_corr, v_tot)
    note = f" [excl. {tot-v_tot} zeroed items]" if v_tot < tot else ""
    print(f"  {cond:16s}: {v_corr:2d}/{v_tot:2d} ({100*v_corr/v_tot:5.1f}%) CI {ci} | targeted={100*v_targ/v_tot:4.1f}%{note} | errs: {', '.join(errors) if errors else 'none'}")
