# G-ABRAG — 10-slide outline for the project viva

Numbers below are taken from `results/summary.md`; regenerate that file before presenting.

---

## Slide 1 — Title
**G-ABRAG: Grounded and Calibrated Confidence for Adaptive Budgeted RAG**
Vishal Bharathi G · B.Tech AI & DS · IIIT Sri City · Additional project
Base paper: A. Kamthan, *AB-RAG*, arXiv:2606.29090 (2026)

*Say:* I reproduced a recent adaptive-RAG paper, implemented the two improvements its author
listed as future work, and measured honestly whether they help.

## Slide 2 — The problem
- Standard RAG always retrieves a fixed K passages: wasteful for easy questions, too little for hard ones.
- Adaptive RAG: decide per question how much to retrieve.
- AB-RAG's recipe (training-free): answer with K=5 → compute a confidence → if low, add 5 passages; at most 3 rounds.
- Figure: the loop (reuse `paper/figures/fig1_pipeline.png`).

## Slide 3 — AB-RAG's confidence and its two documented weaknesses
- conf = 0.7·S1 + 0.05·S2 + 0.25·S3, stop if conf ≥ 0.6
  - S1 model certainty (token probability / self-consistency)
  - S2 cosine(answer embedding, evidence embedding)
  - S3 variance of reranker scores
- Weakness 1: S2 compares a 2-word answer with 100-word passages → AUROC at or below chance.
- Weakness 2: the weights are set by hand.
- Both are named as future work in the AB-RAG paper itself.

## Slide 4 — Step 1: reproduction
- 44 headline numbers recomputed from the released logs: 0 mismatches.
- Retrieval Recall@k table: identical.
- Fresh Qwen-1.5B run: static EM/F1 identical (34.5 / 47.3); AB-RAG EM 34.0 vs 34.5.
- Three things I found that the paper does not say:
  1. two of four released traces used weights (0.5, 0.4, −0.1), not (0.7, 0.05, 0.25);
  2. the τ-sweep table cannot be recomputed (traces are censored at τ = 0.6);
  3. one AUROC in the signal table has the old sign.
- Table: `paper/tables/tab_repro.tex` (Table I of the paper).

## Slide 5 — Step 2: the grounding signal S2*
- g_lex: best token-F1 between the answer and any passage **window of the answer's length** (+ exact-match flag).
- g_nli: max over passages of P(entail | passage, "The answer to the question 'q' is a.") with nli-deberta-v3-small.
- S2* = ½ g_lex + ½ g_nli.
- Result: S2* > S2 on every trace (e.g. 0.62 vs 0.35 and 0.67 vs 0.38 on the Claude traces).
- Figure: `fig2_signal_auroc.png`.

## Slide 6 — Step 3: calibrated fusion (and how leakage was avoided)
- p̂(correct) = logistic regression on [S1, S2*, S3, g_lex, g_nli, exact, K] — 7 weights + bias.
- Questions (not iterations) split 40 % dev / 60 % test, seed 42; C by grouped 5-fold CV.
- τ chosen on cross-fitted dev predictions, at the same average cost as AB-RAG; frozen before test.
- Complete traces (answers at K = 5, 10, 15 for every question) make every policy exactly replayable; replay = live loop on 100 % of test questions.

## Slide 7 — Results: confidence quality (4 settings: Qwen-1.5B and Llama-3B × HotpotQA and TriviaQA)
- AUROC at K=5 (same answers, so a pure confidence comparison) rises in all four settings:
  +0.056, +0.029 (Qwen) and +0.019, +0.017 (Llama); all p < 0.05.
- Calibration error (ECE) falls from 0.19–0.30 to 0.04–0.07.
- Learned weights alone fix calibration; the grounding features add the discrimination.
- Released Claude traces: AUROC 0.751 → 0.845 and 0.733 → 0.872.
- Figures: `fig3_reliability.png`, `fig4_risk_coverage.png`; Table II of the paper.

## Slide 8 — Results: accuracy and cost
- Same average number of retrieval rounds as AB-RAG (EM difference, McNemar p):
  - TriviaQA / Qwen: **+3.1** (95 % CI [+1.4, +5.0], p < 0.001) — significant
  - HotpotQA / Qwen: +0.7 (p = 0.56) — not significant
  - HotpotQA / Llama: +1.0 (p = 0.11) — not significant
  - TriviaQA / Llama: −0.3 (p = 1.0) — not significant
- Both thresholds tuned on dev: G-ABRAG ahead by +1.0 to +2.5 EM (significant for Llama), using 0.05–0.27 more rounds.
- Extension (return the most confident visited answer): +1.7 to +2.8 EM over AB-RAG, significant in 3 of 4 settings, at 0.18–0.94 more rounds.
- Figure: `fig5_pareto.png`; Tables III and IV of the paper.

## Slide 9 — What did not work (and why)
- NLI entailment with a template hypothesis: near chance; removing it changes nothing. The small NLI model treats "the answer to the question … is X" as neutral, and rewards verbose answers.
- Deeper retrieval does not help these small generators: static EM at K=15 is lower than or within one point of K=5 in every setting; answers flip right→wrong as often as wrong→right. So a better stopping rule has little headroom.
- Lexical grounding cannot catch a wrong answer that is copied verbatim from a distractor passage (5 of 20 inspected cases).
- Could not re-run Claude / Ollama (no key) — only their released traces were analysed.

## Slide 10 — Take-aways and future work
- Reproduction succeeded; three undocumented discrepancies reported.
- Cheapest useful recipe: **exact-span match + token certainty + a logistic calibrator** fitted on a few hundred labelled questions. No extra model needed.
- Honest status: confidence is much better calibrated in all four settings; accuracy at equal cost improves significantly in one of four.
- Next: a QA→declarative converter or stronger NLI; never stop on an abstention; query reformulation for the "retrieve more" step; a stronger generator and a larger corpus; an answer-equivalence metric instead of exact match.
- Everything regenerates with `python make.py all`; every number in the paper is traced in `results/MANIFEST.md`.

---

### Likely viva questions
1. *Why is the test set different from the paper's 200 questions?* — A dev/test split of 200 leaves 80/120; the extended set gives 400/600 and 240/360. The reproduction itself is done on the paper's 200.
2. *Is the fusion "training-free"?* — The LLM is untouched; 8 parameters are fitted on labelled dev questions. That cost (3 generations per dev question) is stated as a limitation.
3. *Did you tune on test?* — No. Weights, C and τ come from dev; the NLI template study is dev-only; the ablation weights were fixed in advance (DECISIONS.md D11, D12, D18, D19).
4. *Why does g_lex get a negative weight?* — Given the exact-match flag, a partial match signals a paraphrase / misspelling / full-sentence answer, which fails exact match.
5. *What is the AUROC gain made of on Claude?* — Partly answer form: verbose answers fail EM and are not short spans. That is useful for predicting EM but is not the same as detecting hallucination.
