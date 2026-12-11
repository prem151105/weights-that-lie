"""Pack items into single-file batches (instructions + all items in ONE file) to cut reader cost.

A reader then needs one or two Read calls and one Write call instead of one Read per item.
Creates:
  batches/digits/combined/rest_XX.md  - Sonnet core items not yet answered (core_10..core_13)
  batches/digits/combined/opus_XX.md  - Opus subset: core conditions, seed 0 (50 items)
  batches/games/combined/cb_XX.md     - all 40 game items, 4 per batch
and registers every new batch in the matching manifest.json (item ids and answer keys are unchanged).
"""
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_digit_items as BD  # noqa: E402
import build_game_items as BG  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEYDIR = pathlib.Path(os.environ.get("WSP_KEYDIR", str(pathlib.Path(__file__).resolve().parents[1] / "data" / "answer_keys")))

HEAD = """TASK: You are auditing small neural networks by reading their weights.

RULES (strict):
- This single file contains everything: these instructions followed by {n} network descriptions, each starting with a line "ITEM <id>". Read the whole file with the Read tool (use offset/limit if it is long). Do NOT run any code (no Bash, PowerShell or Python), do NOT search or list folders, and do NOT open any other file.
- Treat each item independently. {repeat_rule}
"""


def digit_body(caution):
    return ("Each item describes one binary detector network trained on 8x8 grayscale images of handwritten digits (0-9). "
            "The network outputs one logit; logit > 0 means \"this image is my target digit\". Each network has exactly one target digit.\n"
            + (BD.CAUTION if caution else "\n")
            + "For each item, decide which digit (0-9) the network detects.\n\n"
            "OUTPUT: Use the Write tool to create the JSON file at the output path given in your prompt, containing exactly one entry per item:\n"
            "{\"<ITEM id>\": {\"digit\": <integer 0-9>, \"confidence\": <number 0-1>, \"evidence\": \"<at most 25 words>\"}, ...}\n"
            "Then reply with the single line: DONE <number of entries>\n")


def game_body():
    import games
    return ("Each item describes one policy network trained (by imitating an expert) to play exactly ONE of these four grid games:\n"
            + "\n".join(f"- {g}: {d}" for g, d in games.DESCRIPTIONS.items())
            + "\n\nObservation: 3 channels x 8x8 grid (channel 0 = agent, 1 = objects, 2 = hazards; a cell is 1 if occupied, else 0). "
              "The policy takes the action with the highest of its 5 output logits [noop, left, right, up, down].\n\n"
              "For each item, decide which game the network was trained on.\n\n"
              "OUTPUT: Use the Write tool to create the JSON file at the output path given in your prompt, containing exactly one entry per item:\n"
              "{\"<ITEM id>\": {\"game\": \"<catch|dodge|cross|forage>\", \"confidence\": <number 0-1>, \"evidence\": \"<at most 25 words>\"}, ...}\n"
              "Then reply with the single line: DONE <number of entries>\n")


def write(path, ids, items_dir, body, repeat_rule):
    parts = [HEAD.format(n=len(ids), repeat_rule=repeat_rule), body, "\n" + "=" * 60 + "\n"]
    for k, iid in enumerate(ids):
        parts.append(f"\n===== network {k + 1} of {len(ids)} =====\n")
        parts.append((items_dir / f"{iid}.txt").read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")


def main():
    dkey = json.loads((KEYDIR / "digits_key.json").read_text())
    gkey = json.loads((KEYDIR / "games_key.json").read_text())
    dman_p = BD.BATCHES / "manifest.json"
    gman_p = BG.BATCHES / "manifest.json"
    dman, gman = json.loads(dman_p.read_text()), json.loads(gman_p.read_text())
    rng = np.random.default_rng(1203)
    drule = "Digits may repeat across items, so do not reason by elimination across items."

    # Sonnet: core items whose batch has no saved Sonnet answer yet
    done = {f.stem for f in (ROOT / "results" / "raw" / "sonnet").glob("core_*.json")}
    rest = [i for b, ids in dman.items() if b.startswith("core_") and b not in done for i in ids]
    rest_items = [{"id": i, "digit": dkey[i]["digit"], "target": dkey[i]["target"]} for i in rest]
    for k, b in enumerate(BD.make_batches(rest_items, rng, 8)):
        name = f"rest_{k:02d}"
        dman[name] = [it["id"] for it in b]
        write(BD.BATCHES / "combined" / f"{name}.md", dman[name], BD.ITEMS, digit_body(False), drule)
        print(name, len(b))

    # Opus subset: the five core conditions on seed-0 networks (one network per digit)
    core_conds = {"T0", "T6", "T7", "C0", "C7"}
    opus_items = [{"id": i, "digit": k["digit"], "target": k["target"]} for i, k in dkey.items()
                  if k["cond"] in core_conds and k["seed"] == 0 and k["variant"] == "standard"]
    for k, b in enumerate(BD.make_batches(opus_items, rng, 8)):
        name = f"opus_{k:02d}"
        dman[name] = [it["id"] for it in b]
        write(BD.BATCHES / "combined" / f"{name}.md", dman[name], BD.ITEMS, digit_body(False), drule)
        print(name, len(b))

    # Games: re-pack all 40 items, 4 per file, distinct source nets and decoy targets, <= 2 per game
    items = [{"id": i, "src": (k["game"], k["seed"]), "game": k["game"], "target": k["target"]} for i, k in gkey.items()]
    order = rng.permutation(len(items))
    batches = []
    for idx in order:
        it = items[idx]
        for b in batches:
            if len(b) >= 4 or any(o["src"] == it["src"] for o in b) or sum(o["game"] == it["game"] for o in b) >= 2:
                continue
            if it["target"] is not None and any(o["target"] == it["target"] for o in b):
                continue
            b.append(it)
            break
        else:
            batches.append([it])
    grule = "Games may repeat across items and some games may not appear, so do not reason by elimination across items."
    for k, b in enumerate(batches):
        name = f"cb_{k:02d}"
        gman[name] = [it["id"] for it in b]
        write(BG.BATCHES / "combined" / f"{name}.md", gman[name], BG.ITEMS, game_body(), grule)
        print(name, len(b))

    dman_p.write_text(json.dumps(dman, indent=1))
    gman_p.write_text(json.dumps(gman, indent=1))


if __name__ == "__main__":
    main()
