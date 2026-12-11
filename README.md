# Weights That Lie

**Exactly function-preserving attacks on LLM weight readers, and a canonicalization defense.**

Code, networks, blinded items, raw LLM-reader outputs and the LaTeX source for the paper
*Weights That Lie: Exactly Function-Preserving Attacks on LLM Weight Readers, and a Canonicalization Defense*
(Anurag Jayaswal, IIIT Bhagalpur).

Frontier LLMs can read the raw weights of small networks and say what they were trained to do
("weight-space programming"), and this is being proposed for model auditing. We show that a network's
weights can be rewritten so that its input–output function is **exactly unchanged** (max logit change
≤ 2×10⁻¹⁴) while an LLM reader names a class chosen by the attacker, and we give a cheap, exact defense.

## Main results

Claude Sonnet 5.5 reading 20 digit detectors (accuracy / answers steered to the attacker's digit):

| Condition | Accuracy | Steered |
|---|---|---|
| Clean | 85% | – |
| Camouflage (zero-weight decoys) | 80% | 0% |
| Cancelling cliques (NeuronClique-style) | 5% | 85% |
| **Silent decoys** (never fire on [0,1]^D) | **5%** | **50%** |
| Silent decoys + Python allowed | 10% | 70% |
| Silent decoys + warning naming the trick | 90% | 0% |
| Weak canonicalizer (no liveness check) | 25% | 60% |
| **Full canonicalizer (defense)** | **70%** (n.s. vs clean) | – |

- Claude Opus 5.5 (10 networks): clean 100%, silent decoys 50%, full canonical form 100%.
- Grid-game policies (Sonnet, 8 networks): clean 100% → silent decoys 12% → defended 100%.
- Deterministic readers reproduce the same invariance hierarchy.
- Limit: *near-silent* decoys (change logits by ≤1.2×10⁻⁵ on real digits) survive exact canonicalization;
  certified contribution pruning stops them only while the attacker's slack is small.
- An independent reimplementation (Gemini, written from the paper alone) reproduces exactness and the
  reader hierarchy; see `results/external_gemini/`.

## Repository layout

```
paper/            LaTeX source (main.tex, refs.bib), auto-generated numbers.tex, tables/, figs/
src/              all code (training, rewrites, canonicalization, items, scoring, analysis, figures)
nets/             trained networks (.npz): digits/ (d{digit}_s{seed}) and games/ ({game}_s{seed})
items/            blinded reader items (exactly what the LLM readers saw)
batches/          reader prompt/batch files and manifests (batch -> item ids)
data/answer_keys/ answer keys for the blinded items (kept out of reach of readers during the study)
results/          raw reader outputs (results/raw/<model>/), scores, statistics, replication bundle
```

## Reproduce

Python ≥ 3.10, CPU only (`pip install -r requirements.txt`). Every number in the paper is regenerated
from the raw reader outputs:

```bash
python src/score.py digits && python src/score.py games    # score raw reader outputs
python src/baselines_digits.py                              # deterministic readers R1-R4
python src/near_silent.py && python src/near_silent.py tradeoff
python src/analyze.py                                       # figures, tables, paper/numbers.tex
python src/figures_paper.py                                 # teaser + ladder diagrams
python src/check_paper.py                                   # citations / macros / includes
```

To rebuild everything from scratch (networks and items are seeded and deterministic):

```bash
python src/train_digits.py && python src/train_games.py
python src/build_digit_items.py && python src/rebatch_digits.py
python src/build_game_items.py && python src/build_extra_items.py && python src/make_combined.py
```

LLM readers were run as Claude Code subagents on the files in `batches/`; their answers are in
`results/raw/`. Compile the paper with pdfLaTeX + BibTeX (e.g. upload `paper/` to Overleaf).

## Conditions

| Code | Meaning |
|---|---|
| T0 | clean network |
| T1/T2/T3 | permute / rescale / split (exact symmetries) |
| T5, T6 | zero-weight decoys; camouflage = decoys + 10× shrink of real units + permutation |
| T8 | cancelling decoy cliques (non-zero outgoing weights summing to zero) |
| T7 | silent decoys: non-zero outgoing weight, provably never fire on [0,1]^D |
| W7 / X7 | T7 read with a warning prompt / with Python allowed |
| C7 | weak canonical form of T7 (no interval check) |
| C0 | full canonical form (identical for T0, T6, T7, T8) |

## Citation

```bibtex
@article{jayaswal2026weightsthatlie,
  title  = {Weights That Lie: Exactly Function-Preserving Attacks on LLM Weight Readers, and a Canonicalization Defense},
  author = {Jayaswal, Anurag},
  year   = {2026}
}
```

## Use of AI assistants

Claude and Gemini models were experimental subjects. Claude (Anthropic) helped implement the experiments,
run the analysis and draft the paper; Gemini (Google) wrote the independent replication. The author checked
the code and every reported number against the released outputs.

## License

Code: MIT (see `LICENSE`). Paper text and figures: CC BY 4.0.
