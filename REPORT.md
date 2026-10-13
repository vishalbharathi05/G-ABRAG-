# Additional Project Report — G-ABRAG

**Student:** Vishal Bharathi G, B.Tech Artificial Intelligence & Data Science, Indian Institute of Information Technology Sri City
**Title:** G-ABRAG: Grounded and Calibrated Confidence for Adaptive Budgeted Retrieval-Augmented Generation
**Base paper:** Ansh Kamthan, *AB-RAG: Adaptive Budgeted Retrieval-Augmented Generation for Reliable Question Answering*, arXiv:2606.29090, 2026 (code: github.com/AnshKamthan/adaptive-budgeted-rag, MIT).
**Deliverables:** conference paper `paper/gabrag.pdf` · code `gabrag/`, `scripts/`, `tests/` · results `results/` · this report · `slides_outline.md`.

---

## 1. What the base paper does

AB-RAG makes the retrieval depth of a RAG system adaptive without any training. For each
question it answers with the top-5 passages (BM25 ∪ dense → RRF → cross-encoder rerank),
computes a confidence `0.7·S1 + 0.05·S2 + 0.25·S3`, and, while the confidence is below 0.6,
adds 5 more passages, for at most 3 rounds. S1 is the model's certainty, S2 a cosine similarity
between the answer and the evidence embeddings, S3 the variance of the reranker scores.
The paper itself reports that S2 does not work for short answers and that the weights are
hand-set, and lists a grounding signal and learned weights as future work.

## 2. What I reproduced

| Item | Outcome |
|---|---|
| Headline numbers (EM, F1, avg. iterations, AUROC, high/low-confidence split; 4 runs) recomputed from the released logs with my own metric code | 44 of 44 identical |
| Open-retrieval Recall@{5,10,20,50} for BM25 / dense / hybrid / reranked on both corpora, with my refactored retriever | identical (max difference 0.0) |
| Evidence sets rebuilt for every logged iteration (checked against the logged S2 and S3) | within 0.01 for 100 % of iterations |
| Fresh end-to-end run, Qwen2.5-1.5B on HotpotQA (n = 200) | static EM / F1 34.5 / 47.3 (paper 34.5 / 47.3); AB-RAG EM 34.0 at 1.09 iterations (paper 34.5 at 1.09) |

Three discrepancies between the paper and its released artefacts (all documented, none changes
the paper's conclusions):

1. The released HotpotQA/Qwen and HotpotQA/Claude traces were produced with weights
   **(0.5, 0.4, −0.1)**, not the stated (0.7, 0.05, 0.25). I recovered this by least squares
   from the logged signals (residual < 1e-4). With the stated weights the fresh Qwen run gives
   EM 35.5 at 1.20 iterations.
2. The threshold-sweep table cannot be recomputed from the released traces, because they stop
   logging at the first iteration with confidence ≥ 0.6 (they are censored).
3. The S3 AUROC printed for Qwen (0.429) is the old penalty-sign value; with the reward sign
   used in the rest of the paper it is 0.571.

Not reproduced: Claude Haiku and Ollama/Llama runs (no API key and no Ollama on my machine).

## 3. What I changed (G-ABRAG)

1. **Grounding signal S2\*** replacing S2:
   * `g_lex` — best token-F1 between the normalised answer and any passage window of the
     answer's length (+ up to 2 tokens), and a binary exact-match flag;
   * `g_nli` — max over passages of P(entailment) from `cross-encoder/nli-deberta-v3-small`
     for the hypothesis "The answer to the question '{q}' is {a}.";
   * `S2* = 0.5·g_lex + 0.5·g_nli`.
2. **Calibrated fusion** replacing the hand-set weights: an L2 logistic regression on
   `[S1, S2*, S3, g_lex, g_nli, exact, K]` predicting whether the answer is an exact match.
   Questions are split 40 % dev / 60 % test (seed 42); C is chosen by question-grouped 5-fold CV;
   the stopping threshold τ is chosen on cross-fitted dev predictions at the same average
   retrieval cost as AB-RAG and frozen before testing. A unit test asserts that no question is on
   both sides of any split.
3. **Engineering**: a refactored, tested package in which baseline and G-ABRAG share the same
   retrieval, prompt and loop code; disk caches for every expensive call; complete traces
   (answers at K = 5, 10, 15 for all questions) that make every stopping policy exactly
   replayable (replay equals the live loop on 100 % of test questions).
4. One extension, declared before testing: return the highest-confidence answer among the
   visited depths instead of the last one.

## 4. What worked

<!-- WORKED:BEGIN -->
* **The grounding signal beats the original S2 on every trace.** AUROC of S2 vs S2\*:
  0.351 vs 0.621 and 0.377 vs 0.673 on the released Claude traces; 0.454 vs 0.592 and 0.510 vs 0.640
  on my Qwen runs; 0.518 vs 0.630 and 0.610 vs 0.720 on my Llama runs. The lexical component g_lex
  alone reaches 0.826 on the Claude traces.
* **The fused confidence is better in all four settings I could run** (600 HotpotQA and 360 TriviaQA
  test questions; Qwen2.5-1.5B and Llama-3.2-3B). On identical answers (K = 5) the AUROC rises by
  +0.056, +0.029, +0.019 and +0.017 (all p < 0.05), and the expected calibration error falls from
  0.19–0.30 to 0.04–0.07.
* **Learning the weights fixes calibration; the grounding features add discrimination.** With the
  original three signals, learned weights leave AUROC unchanged but cut ECE (e.g. 0.303 → 0.060);
  adding the grounding features then raises AUROC.
* **On the released Claude traces** (which I could not re-run), cross-fitted fusion raises the AUROC of
  the returned answers from 0.751 to 0.845 (HotpotQA) and from 0.733 to 0.872 (TriviaQA).
* **TriviaQA / Qwen:** at the same average retrieval cost, G-ABRAG improves exact match by +3.1 points
  (95 % CI [+1.4, +5.0], McNemar p < 0.001).
* **Best-answer extension** (return the most confident of the visited answers): +1.7 to +2.8 EM over
  AB-RAG, significant in three of four settings, but it uses 0.18–0.94 more retrieval rounds.
* **Engineering:** 41 unit tests pass; replay equals the live loop on 100 % of test questions; the
  rebuilt evidence matches the authors' logged signals on 100 % of iterations.
<!-- WORKED:END -->

## 5. What did not work

<!-- FAILED:BEGIN -->
* **Accuracy at equal cost is mostly unchanged.** The EM difference to AB-RAG is not significant in
  three of four settings: +0.7 (HotpotQA/Qwen, p = 0.56), +1.0 (HotpotQA/Llama, p = 0.11) and −0.3
  (TriviaQA/Llama, p = 1.0).
* **The NLI half of S2\* contributes nothing.** With the template hypothesis, entailment is near
  chance (AUROC 0.45–0.59 on dev for five templates) and anti-predictive on the Claude traces
  (0.36 and 0.33). Removing g_nli from the fusion changes no metric. The small NLI model treats
  "The answer to the question … is X" as neutral and rewards verbose answers.
* **Hand-weighted use of S2\*** (drop-in or with re-balanced weights) does not improve AUROC; the
  signal only pays off with learned weights.
* **Deeper retrieval does not help these small generators.** Static EM at K = 5 / 10 / 15 is
  38.8 / 38.7 / 39.5 (Qwen, HotpotQA), 50.6 / 48.6 / 48.9 (Qwen, TriviaQA), 39.8 / 36.5 / 36.8
  (Llama, HotpotQA) and 51.9 / 56.7 / 50.0 (Llama, TriviaQA). Answers flip right→wrong about as often
  as wrong→right, so a better stopping rule has little to gain. This matches the null result the
  base paper reported for Qwen.
* **Lexical grounding has blind spots** (20 hand-inspected disagreements, `results/error_analysis.md`):
  5 were answers copied verbatim from a distractor passage (grounded but wrong), 8 were correctly
  flagged as ungrounded but more retrieval did not fix them, and in 2 the loop stopped on an
  "unknown" answer because the dev-chosen threshold is very low.
* **Part of the AUROC gain on Claude is about answer form:** verbose answers fail exact match and
  are not short spans. That predicts EM but is not the same as detecting hallucination.
* **Not done:** Claude/Ollama re-runs (no API key, no Ollama); Phase 2c (query reformulation).
<!-- FAILED:END -->

## 6. Time and cost

<!-- COST:BEGIN -->
| Item | Amount |
|---|---|
| API spend | **$0** (no API key was available; all generation was local) |
| Hardware | one laptop, NVIDIA RTX 3050 Laptop GPU (4 GB), 15 GB RAM, Windows 11 |
| Qwen2.5-1.5B generation | 5,250 answers, about 80 minutes of GPU time |
| Llama-3.2-3B (4-bit) generation | 4,800 answers, about 130 minutes of GPU time |
| Retrieval, reranking, NLI, signals | under an hour of GPU time in total |
| Whole project, wall-clock | one sitting of roughly 6.5 hours (13 October 2026) |
| Re-running from the committed caches | minutes, no LLM needed (`python make.py all`) |
<!-- COST:END -->

## 7. Integrity statement

* Every number in the paper, tables and figures is read from a JSON/JSONL file written by the
  code; `results/MANIFEST.md` maps each table cell, in-text number and figure to its file and key,
  and `scripts/90_check_paper_numbers.py` checks the manuscript against `results/`.
* Nothing was tuned on the test split (see `DECISIONS.md`, D11–D12, D18–D19).
* The original repository is kept unmodified in `baseline/`; the base paper's text was not
  copied — it is paraphrased and cited.
* All 29 references were verified against the arXiv API or Crossref.
* Seeds are fixed (42) and every run's configuration is logged in its result file.
* Assistance: the implementation, experiments and drafting were carried out with an AI coding
  assistant (Claude Code) under my direction; I am responsible for checking and presenting the work.
