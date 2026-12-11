"""Re-pack the existing (already blinded) digit items into priority waves without touching item ids or the key.

core : T0, T6, T7, C0, C7   (clean / naive camouflage / adaptive attack / full defense / weak defense)
sym  : T1, T2, T3, T5       (pure symmetries and decoys without magnitude camouflage)
warn : W6                   (camouflage + caution prompt)
Writes batches/digits/<wave>_<k>.md and updates batches/digits/manifest.json (keeps older entries).
"""
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_digit_items as B  # noqa: E402

KEYDIR = pathlib.Path(os.environ.get("WSP_KEYDIR", str(B.KEYDIR)))
WAVES = {"core": ["T0", "T6", "T7", "C0", "C7"], "sym": ["T1", "T2", "T3", "T5"], "warn": ["W6"]}


def main():
    key = json.loads((KEYDIR / "digits_key.json").read_text())
    manifest = json.loads((B.BATCHES / "manifest.json").read_text())
    rng = np.random.default_rng(7)
    for wave, conds in WAVES.items():
        items = [{"id": i, "digit": k["digit"], "target": k["target"]} for i, k in key.items()
                 if k["cond"] in conds and k["variant"] != "pilot"]
        batches = B.make_batches(items, rng, B.BATCH_SIZE)
        # merge tiny tail batches into a final mixed batch when constraints allow
        for k, b in enumerate(batches):
            name = f"{wave}_{k:02d}"
            B.write_batch(name, b, caution=(wave == "warn"))
            manifest[name] = [it["id"] for it in b]
        print(wave, len(items), "items ->", [len(b) for b in batches])
    (B.BATCHES / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
