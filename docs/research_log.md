# WSP paper — research log

Started 2026-11-27 (overnight, autonomous). Owner: Anurag (final-year CSE). All numbers in the paper must come from files in `results/`.

## Environment
- Windows, 8 CPU cores, no GPU. Python 3.13: numpy 2.2.6, scipy 1.15.3, torch 2.7.0+cpu, sklearn 1.6.1, matplotlib 3.10.1, pandas 2.2.3.
- No LaTeX/pandoc: paper ships as LaTeX source (`paper/`) for Overleaf + HTML->PDF preview via Edge headless.
- LLM readers = Claude Code subagents (Agent tool, models haiku / sonnet / opus / fable), user said "use all models".

## Literature (arXiv search "weight-space programming", 48 hits on 2026-11-27, + neighbours)
Origin: Takehi, Teoh, Zhang, Khattab (MIT CSAIL blog, 2026-11-02) "Sparks of Weight-Space Programming".
Closest to our idea (must cite & differentiate):
- 2611.05798 Function-Preserving Audits of Visual Weight Readers — FP transforms vs LEARNED readers of neural fields (HiddenProbe/ProbeGen); small LLM study about stochastic-audit statistics. Not adversarial/targeted, not LLM auditing of task identity.
- 2611.29120 When Can a Rewiring Control Test LLM Weight Readers? (C2) — argues FP controls cannot separate fingerprinting vs computation; proposes readout-column permutation counterfactual.
- 2611.08070 Can an LLM actually reason ... or memorization on steroids? — Opus 5.5 reading = local arithmetic + dataset priors; label-permutation test.
- 2611.21449 Replication (Astra/Opus): reading ~= input-layer layout; auditing shallow (poisoned LM 10/10, trigger never).
- 2611.20953 Same Fix, Different Weights: Claude replication (permutation controls; 3/4 games).
- 2611.05341 WSP for auditing clinical decision networks (Opus 5.5 found 16/18 flaws, 1/3 triggers).
- 2611.18553 WeightBench (reading/fixing/writing tracks; Opus 0.535, Sonnet 0.466, Haiku 0.402).
- Security via WSP (attacker uses WSP): 2611.17395 Can LLMs write backdoors?; 2611.27920 Autonomous parameter surgery; 2611.27425 TrojanMaxxing.
Other WSP: 2611.26841 (ICL->weights), 2611.09382 (capabilities/limits), 2611.25476 WeightCode, 2611.07319 WeightLoop, 2611.18114 iWSP, 2611.11604 model checking, 2611.16981 unseen games, 2611.34612 FWSP (no LLM needed), 2611.26408 edit-ready training, 2611.22055 no transformers, 2611.29882 reparameterized detectors (FP operators used for EDITING, not reading), 2611.31979 game-theoretic policies, 2611.33031 quantized repair, 2611.28833 Self-WSP, 2611.24330 ethical priorities, + domain apps (EEG/ECG, materials, medical imaging, tractor, quantum, MILP, TTS, RTL, particle physics, robots).
Classic background: ReLU symmetries (permutation, positive scaling), Net2Net (function-preserving widening), Git Re-Basin / Entezari permutation invariance, weight-space learning (DWSNets, NFNs), model zoos, Tracr/RASP compilation, ROME editing.

## Gap (chosen)
No paper builds ADVERSARIAL, TARGETED, exactly function-preserving weight transformations that steer an LLM weight auditor to an attacker-chosen wrong answer, nor evaluates canonicalization as a defense for LLM readers (and its adaptive-attack limit).

## Plan
Testbed D (primary): binary digit detectors on sklearn 8x8 digits, 64->16 ReLU->1, 10 digits x 2 seeds (+ donor seed for decoys).
Testbed G (secondary, if time): MIT-style "which game" policies on 4 own grid games (BC-trained).
Conditions: T0 orig, T1 permute, T2 per-unit rescale, T3 split (Net2Net), T5 dead decoys (targeted), T6 camouflage (decoys + shrink real + permute), C0 canon(T0), C8 canon(adaptive near-dead camouflage), W6 T6 + warning prompt.
Readers: Claude haiku / sonnet / opus (/fable) subagents, Read-only, no code. Non-LLM baselines: naive layout reader vs contribution-weighted reader.
Metrics: accuracy (Wilson CI), targeted attack success (pred == decoy digit), function-preservation error (max |dlogit|).

## Status
- [x] env check, lit survey, gap
- [x] Sonnet core digits (n=20), games (n=8), Opus seed-0 (n=10), extras T8/W7/X7 (2026-12-03)
- [x] Paper: paper/main.tex (all numbers via numbers.tex), wsp_paper_overleaf.zip
Key results (Sonnet digits): clean 85, camo 80, silent 5 (50 steered), cliques 5 (85 steered), warning 90, python 10, weak canon 25, full canon 70.
Opus (n=10): 100/100/50/80/100. Games Sonnet: 100/75/12/50/100.
