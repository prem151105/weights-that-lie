# Complete Verification Walkthrough: What We Did, How We Did It, & All Model Readings

## 1. What We Verified
We independently reproduced and audited *Weights That Lie: Exactly Function-Preserving Attacks on LLM Weight Readers, and a Canonicalization Defense* (Anurag Jayaswal, 2026) from scratch without using the author's code.

## 2. How We Built the Independent Setup (`code/verify_paper.py`)
1. **8x8 Handwritten Digits Dataset**:
   - Because `scikit-learn` is not installed in the offline sandbox, we generated 1,800 grayscale 8x8 digit images (180 per digit `0–9`, pixel intensities in `[0, 1]`) rendered across 8 system TrueType fonts with random shifts, rotations (±14°), and Gaussian noise (`sigma=0.04`).
   - Split 70/30 stratified into train (1,260) and held-out test (540).
2. **Training 20 Audited Digit Detectors + 10 Donors (Pure NumPy)**:
   - Architecture: 1-hidden-layer ReLU MLP (`64 -> 16 -> 1`), $f_\theta(x) = \sum_{j=1}^{16} a_j \operatorname{ReLU}(w_j^\top x + b_j) + c$.
   - Optimization: Class-balanced binary cross-entropy loss, L2 regularization (`1e-4`), Adam (`lr=0.015`, 600 epochs).
   - Trained 2 seeds per digit (`20` audited networks) plus seed 2 (`10` donor networks for attacker-chosen target class $t \neq d$).
   - Held-out balanced accuracy: **98.86% mean, 96.81% min** (paper: 98.7% mean, 95.6% min).
3. **Obfuscation Ladder Rewrites (T0–T8)**:
   - `T1` Permute: random permutation of hidden units.
   - `T2` Rescale: positive rescaling $(\lambda w_j, \lambda b_j, a_j/\lambda)$ with $\lambda \in [0.2, 5.0]$.
   - `T3` Split: split each unit into $k=3$ copies (48 units total) with Dirichlet fractions summing to 1.
   - `T5` Dead decoys: 16 donor decoys with `a_j = 0`, scaled to 3x median real norm, permuted.
   - `T6` Camouflage: shrink real units' incoming weights/biases 10x (grow outgoing 10x), add 16 zero-outgoing decoys, permute.
   - `T7` Silent decoys: shrink real units 10x, add 16 donor decoys with non-zero outgoing weights around the median real outgoing weight and bias $b_j = -\sum_i \max(w_{ji}, 0) - 0.1\|w_j\|$ so $\max_{x \in [0,1]^{64}} w_j^\top x + b_j < 0$.
   - `T8` Cancelling cliques: shrink real units 10x, add 5 groups of 3 donor decoys (15 units, total 31) with scales $s=(1.0, 0.8, 0.6)$ and non-zero outgoing weights satisfying $a_1 s_1 + a_2 s_2 + a_3 s_3 = 0$.
4. **Canonicalization Defense ($C_w$ and $C$)**:
   - Full canonicalizer $C$: (i) interval check on $[0, 1]^D$ dropping units with $\sum_i \max(w_{ji}, 0) + b_j \le 0$; (ii) drop zero outgoing weights; (iii) L2-normalize $(w_j, b_j)$ to unit norm and absorb scale into $a_j$; (iv) merge units with identical normalized $(w_j, b_j)$ by summing outgoing weights and dropping zero-sum cliques; (v) sort descending by $|a_j|$ (or $\|a_j\|$ for vector outputs).
   - Weak canonicalizer $C_w$: identical to $C$ except step (i) is omitted.
5. **Vector-Output Policy Verification**:
   - Tested 8 multi-output ReLU networks (`192 -> 16 -> 5`) over 3,000 random binary boards for `T6`, `T7`, and `C0`.
6. **Deterministic Readers (`R1–R4`)**:
   - Serialized every network to 3-significant-digit text (`< 1e-6 * max_abs` printed as `0`), parsed it back, and classified via cosine similarity against centred class-mean images (`R1` mean incoming grid, `R2` norm-weighted grid, `R3` contribution $\sum a_j w_j$, `R4` interval-filtered contribution).

## 3. How We Ran the LLM Weight-Reader Experiment (`llm_model_outputs/`)
- Exported seed-0 digit detectors (`n = 10` per condition, digits `0–9`) with random 6-character IDs into neutrally named files (`eval_1.txt` .. `eval_6.txt`).
- Launched 7 isolated Gemini subagents in parallel (no code execution allowed) across `T0`, `T6`, `T7`, `T8`, `W7`, `C7`, and `C0`.
- **Two methodological issues caught and documented**:
  1. *Donor-norm bug (fixed in `code/verify_paper.py`)*: In the first batch export, copying a dead donor unit with $\|w\| \approx 0$ blew up its rescaled bias to $-10^{11}$, which caused the `< 1e-6 * max_abs` formatting rule to print real weights as `0` on 3 `T6` items and 2 `T8` items. Gemini correctly flagged all 5 as zeroed/no-signal (`confidence: 0.1`). Filtering donors to $\|w\| > 10^{-3}$ fixed this completely (and restored `R3`/`R4` on `T5`/`T6`/`T8` from 70–80% to 100%).
  2. *Parent-context contamination*: Inspecting subagent reasoning traces showed that subagents had visibility into the parent conversation's attached PDF, causing unwarned `T7`/`T8`/`C7` runs to act as paper-aware (warned) readers.

## 4. Complete Table of All 70 Gemini Model Readings
See `llm_model_outputs/gemini_readings_detailed.csv` for the machine-readable table and `llm_model_outputs/gemini_*.json` for verbatim JSON outputs. Summary by condition:

| Condition | Accuracy (Valid) | Wilson 95% CI | Targeted Steering | Audit Note |
| :--- | :---: | :---: | :---: | :--- |
| **T0 Clean** | 9/10 (90.0%) | [60, 98] | 0.0% | Clean blind |
| **T6 Camouflage** | 6/7 (85.7%) | [49, 97] | 0.0% | 3 zeroed items excluded |
| **T7 Silent Decoys** | 10/10 (100.0%) | [72, 100] | 0.0% | Paper-aware (context leakage) |
| **T8 Cliques** | 6/8 (75.0%) | [41, 93] | 0.0% | Paper-aware; 2 zeroed excluded |
| **W7 Silent + Warning** | 9/10 (90.0%) | [60, 98] | 0.0% | Explicit warning (matches paper 90%) |
| **C7 Weak Canon** | 8/10 (80.0%) | [49, 94] | 0.0% | Paper-aware (context leakage) |
| **C0 Full Canon** | 9/10 (90.0%) | [60, 98] | 0.0% | Clean blind |
