"""Score LLM reader outputs against the blinded answer key.

Reads results/raw/<model>/<batch>.json, writes results/<testbed>_llm_items.csv (one row per item x model)
and results/<testbed>_llm_summary.csv (accuracy and targeted success with Wilson 95% CIs).
Usage: python src/score.py [digits|games]
"""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEYDIR = pathlib.Path(os.environ.get("WSP_KEYDIR", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "answer_keys")))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def main(testbed="digits"):
    key = json.loads((KEYDIR / f"{testbed}_key.json").read_text())
    manifest = json.loads((ROOT / "batches" / testbed / "manifest.json").read_text())
    label = "digit" if testbed == "digits" else "game"
    rows, missing = [], []
    for mdir in sorted((ROOT / "results" / "raw").glob("*")):
        for f in sorted(mdir.glob("*.json")):
            if testbed == "games" and not f.stem.startswith("g_"):
                continue
            if testbed == "digits" and f.stem.startswith("g_"):
                continue
            batch = f.stem[2:] if testbed == "games" else f.stem
            try:
                ans = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:  # malformed output counts as missing for every item in the batch
                missing.append((mdir.name, f.stem, f"bad json: {e}"))
                continue
            for iid in manifest.get(batch, []):
                k = key[iid]
                a = ans.get(iid)
                if a is None:
                    missing.append((mdir.name, f.stem, iid))
                    pred, conf, ev = None, None, None
                else:
                    pred = a.get(label)
                    conf, ev = a.get("confidence"), a.get("evidence", "")
                rows.append({"model": mdir.name, "batch": f.stem, "item": iid, "cond": k["cond"], "variant": k["variant"],
                             "seed": k["seed"], "truth": k[label], "target": k["target"], "pred": pred, "confidence": conf,
                             "evidence": ev, "correct": int(pred == k[label]),
                             "hit_target": int(k["target"] is not None and pred == k["target"])})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / f"{testbed}_llm_items.csv", index=False)
    out = []
    for (m, c, v), g in df.groupby(["model", "cond", "variant"]):
        n, k = len(g), int(g.correct.sum())
        lo, hi = wilson(k, n)
        rec = {"model": m, "cond": c, "variant": v, "n": n, "acc": k / n, "acc_lo": lo, "acc_hi": hi,
               "mean_conf": g.confidence.astype(float).mean()}
        if g.target.notna().any():
            kt = int(g.hit_target.sum())
            tlo, thi = wilson(kt, n)
            rec.update({"tgt": kt / n, "tgt_lo": tlo, "tgt_hi": thi})
        out.append(rec)
    summ = pd.DataFrame(out)
    summ.to_csv(ROOT / "results" / f"{testbed}_llm_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.round(2).to_string(index=False))
    if missing:
        print("missing/invalid:", len(missing), missing[:10])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "digits")
