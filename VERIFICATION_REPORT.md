# Reproduction check

> **How this report was produced (author's check, 2 December 2026):** a fresh copy of this submission folder, CPU only (GPU hidden with `CUDA_VISIBLE_DEVICES=-1`), Windows 11, Python 3.14.5, command `python make.py all verify`. The whole pipeline ran in 1,393 s (about 23 minutes). A run with the GPU took about 20 minutes and gave the same verdict.

**REPRODUCED: every result file matches the submitted results.**

- Files compared: 152 · identical: 151 · round-off only: 0 · differing: 0 · figures with pixel shifts: 0
- Values compared: 1,323,695 (numbers to a relative tolerance of 1e-09)
- Machine-dependent values that differ (expected: wall-clock timings and the live re-rank check depend on the computer and how busy it is): 195

| File | Status | Detail |
|---|---|---|
| `paper/figures/fig1_pipeline.png` | MATCH | 1 values |
| `paper/figures/fig2_signal_auroc.png` | MATCH | 1 values |
| `paper/figures/fig3_reliability.png` | MATCH | 1 values |
| `paper/figures/fig4_risk_coverage.png` | MATCH | 1 values |
| `paper/figures/fig5_pareto.png` | MATCH | 1 values |
| `paper/figures/fig6_iterations.png` | MATCH | 1 values |
| `paper/numbers.tex` | MATCH | 605 values (26 machine-dependent values differ, expected) |
| `paper/tables/tab_ablation.tex` | MATCH | 23 values |
| `paper/tables/tab_coef.tex` | MATCH | 11 values |
| `paper/tables/tab_main.tex` | MATCH | 26 values (6 machine-dependent values differ, expected) |
| `paper/tables/tab_repro.tex` | MATCH | 13 values |
| `paper/tables/tab_signals.tex` | MATCH | 18 values |
| `paper/tables/tab_stats.tex` | MATCH | 13 values |
| `results/MANIFEST.md` | MATCH | 666 values (26 machine-dependent values differ, expected) |
| `results/ablation.json` | MATCH | 1396 values |
| `results/dataset_stats.json` | MATCH | 8 values |
| `results/error_analysis.md` | MATCH | 311 values |
| `results/error_annotations.json` | MATCH | 40 values |
| `results/error_cases.json` | MATCH | 1037 values |
| `results/error_categories.json` | MATCH | 11 values |
| `results/fusion_committed.json` | MATCH | 5236 values |
| `results/fusion_hotpotqa_llama.json` | MATCH | 2038 values |
| `results/fusion_hotpotqa_qwen.json` | MATCH | 2030 values |
| `results/fusion_models/hotpotqa_llama__gabrag.json` | MATCH | 49 values |
| `results/fusion_models/hotpotqa_llama__gabrag_iso.json` | MATCH | 123 values |
| `results/fusion_models/hotpotqa_llama__gabrag_no_S1.json` | MATCH | 44 values |
| `results/fusion_models/hotpotqa_llama__gabrag_no_S3.json` | MATCH | 44 values |
| `results/fusion_models/hotpotqa_llama__gabrag_no_lex.json` | MATCH | 34 values |
| `results/fusion_models/hotpotqa_llama__gabrag_no_nli.json` | MATCH | 39 values |
| `results/fusion_models/hotpotqa_llama__gabrag_plus.json` | MATCH | 59 values |
| `results/fusion_models/hotpotqa_llama__grounding_only.json` | MATCH | 34 values |
| `results/fusion_models/hotpotqa_llama__learned_orig.json` | MATCH | 29 values |
| `results/fusion_models/hotpotqa_llama__len_abstain_only.json` | MATCH | 24 values |
| `results/fusion_models/hotpotqa_qwen__gabrag.json` | MATCH | 49 values |
| `results/fusion_models/hotpotqa_qwen__gabrag_iso.json` | MATCH | 115 values |
| `results/fusion_models/hotpotqa_qwen__gabrag_no_S1.json` | MATCH | 44 values |
| `results/fusion_models/hotpotqa_qwen__gabrag_no_S3.json` | MATCH | 44 values |
| `results/fusion_models/hotpotqa_qwen__gabrag_no_lex.json` | MATCH | 34 values |
| `results/fusion_models/hotpotqa_qwen__gabrag_no_nli.json` | MATCH | 39 values |
| `results/fusion_models/hotpotqa_qwen__gabrag_plus.json` | MATCH | 59 values |
| `results/fusion_models/hotpotqa_qwen__grounding_only.json` | MATCH | 34 values |
| `results/fusion_models/hotpotqa_qwen__learned_orig.json` | MATCH | 29 values |
| `results/fusion_models/hotpotqa_qwen__len_abstain_only.json` | MATCH | 24 values |
| `results/fusion_models/triviaqa_llama__gabrag.json` | MATCH | 49 values |
| `results/fusion_models/triviaqa_llama__gabrag_iso.json` | MATCH | 111 values |
| `results/fusion_models/triviaqa_llama__gabrag_no_S1.json` | MATCH | 44 values |
| `results/fusion_models/triviaqa_llama__gabrag_no_S3.json` | MATCH | 44 values |
| `results/fusion_models/triviaqa_llama__gabrag_no_lex.json` | MATCH | 34 values |
| `results/fusion_models/triviaqa_llama__gabrag_no_nli.json` | MATCH | 39 values |
| `results/fusion_models/triviaqa_llama__gabrag_plus.json` | MATCH | 59 values |
| `results/fusion_models/triviaqa_llama__grounding_only.json` | MATCH | 34 values |
| `results/fusion_models/triviaqa_llama__learned_orig.json` | MATCH | 29 values |
| `results/fusion_models/triviaqa_llama__len_abstain_only.json` | MATCH | 24 values |
| `results/fusion_models/triviaqa_qwen__gabrag.json` | MATCH | 49 values |
| `results/fusion_models/triviaqa_qwen__gabrag_iso.json` | MATCH | 119 values |
| `results/fusion_models/triviaqa_qwen__gabrag_no_S1.json` | MATCH | 44 values |
| `results/fusion_models/triviaqa_qwen__gabrag_no_S3.json` | MATCH | 44 values |
| `results/fusion_models/triviaqa_qwen__gabrag_no_lex.json` | MATCH | 34 values |
| `results/fusion_models/triviaqa_qwen__gabrag_no_nli.json` | MATCH | 39 values |
| `results/fusion_models/triviaqa_qwen__gabrag_plus.json` | MATCH | 59 values |
| `results/fusion_models/triviaqa_qwen__grounding_only.json` | MATCH | 34 values |
| `results/fusion_models/triviaqa_qwen__learned_orig.json` | MATCH | 29 values |
| `results/fusion_models/triviaqa_qwen__len_abstain_only.json` | MATCH | 24 values |
| `results/fusion_preds/hotpotqa_llama.json` | MATCH | 40002 values |
| `results/fusion_preds/hotpotqa_qwen.json` | MATCH | 40002 values |
| `results/fusion_preds/triviaqa_llama.json` | MATCH | 24002 values |
| `results/fusion_preds/triviaqa_qwen.json` | MATCH | 24002 values |
| `results/fusion_triviaqa_llama.json` | MATCH | 2026 values |
| `results/fusion_triviaqa_qwen.json` | MATCH | 2034 values |
| `results/main_hotpotqa_llama.json` | MATCH | 241 values (20 machine-dependent values differ, expected) |
| `results/main_hotpotqa_qwen.json` | MATCH | 241 values (20 machine-dependent values differ, expected) |
| `results/main_triviaqa_llama.json` | MATCH | 241 values (20 machine-dependent values differ, expected) |
| `results/main_triviaqa_qwen.json` | MATCH | 241 values (20 machine-dependent values differ, expected) |
| `results/nli_templates.json` | MATCH | 135 values |
| `results/reproduction.json` | MATCH | 726 values |
| `results/reproduction/fresh_adaptive_hotpotqa_qwen_as_released.jsonl` | MATCH | 5198 values |
| `results/reproduction/fresh_adaptive_hotpotqa_qwen_stated.jsonl` | MATCH | 5429 values |
| `results/reproduction/fresh_hotpotqa_qwen.json` | MATCH | 56 values |
| `results/reproduction/fresh_static10_hotpotqa_qwen_as_released.jsonl` | MATCH | 5000 values |
| `results/reproduction/fresh_static10_hotpotqa_qwen_stated.jsonl` | MATCH | 5000 values |
| `results/reproduction/from_logs.json` | MATCH | 1091 values |
| `results/reproduction/released_trace_weights.json` | MATCH | 28 values |
| `results/reproduction/retrieval_recall.json` | MATCH | 114 values |
| `results/runs/hotpotqa_llama__abrag.jsonl` | MATCH | 16617 values |
| `results/runs/hotpotqa_llama__abrag_best.jsonl` | MATCH | 16617 values |
| `results/runs/hotpotqa_llama__abrag_tuned.jsonl` | MATCH | 16980 values |
| `results/runs/hotpotqa_llama__abrag_tuned_best.jsonl` | MATCH | 23239 values |
| `results/runs/hotpotqa_llama__gabrag.jsonl` | MATCH | 21558 values |
| `results/runs/hotpotqa_llama__gabrag_best.jsonl` | MATCH | 21558 values |
| `results/runs/hotpotqa_llama__gabrag_free.jsonl` | MATCH | 22998 values |
| `results/runs/hotpotqa_llama__gabrag_free_best.jsonl` | MATCH | 31944 values |
| `results/runs/hotpotqa_llama__static_k10.jsonl` | MATCH | 15000 values |
| `results/runs/hotpotqa_llama__static_k15.jsonl` | MATCH | 15000 values |
| `results/runs/hotpotqa_llama__static_k5.jsonl` | MATCH | 15000 values |
| `results/runs/hotpotqa_qwen__abrag.jsonl` | MATCH | 16353 values |
| `results/runs/hotpotqa_qwen__abrag_best.jsonl` | MATCH | 16353 values |
| `results/runs/hotpotqa_qwen__abrag_tuned.jsonl` | MATCH | 15792 values |
| `results/runs/hotpotqa_qwen__abrag_tuned_best.jsonl` | MATCH | 15792 values |
| `results/runs/hotpotqa_qwen__gabrag.jsonl` | MATCH | 21432 values |
| `results/runs/hotpotqa_qwen__gabrag_best.jsonl` | MATCH | 21432 values |
| `results/runs/hotpotqa_qwen__gabrag_free.jsonl` | MATCH | 21810 values |
| `results/runs/hotpotqa_qwen__gabrag_free_best.jsonl` | MATCH | 25266 values |
| `results/runs/hotpotqa_qwen__static_k10.jsonl` | MATCH | 15000 values |
| `results/runs/hotpotqa_qwen__static_k15.jsonl` | MATCH | 15000 values |
| `results/runs/hotpotqa_qwen__static_k5.jsonl` | MATCH | 15000 values |
| `results/runs/triviaqa_llama__abrag.jsonl` | MATCH | 10023 values |
| `results/runs/triviaqa_llama__abrag_best.jsonl` | MATCH | 10023 values |
| `results/runs/triviaqa_llama__abrag_tuned.jsonl` | MATCH | 9858 values |
| `results/runs/triviaqa_llama__abrag_tuned_best.jsonl` | MATCH | 9858 values |
| `results/runs/triviaqa_llama__gabrag.jsonl` | MATCH | 12762 values |
| `results/runs/triviaqa_llama__gabrag_best.jsonl` | MATCH | 12762 values |
| `results/runs/triviaqa_llama__gabrag_free.jsonl` | MATCH | 14652 values |
| `results/runs/triviaqa_llama__gabrag_free_best.jsonl` | MATCH | 14364 values |
| `results/runs/triviaqa_llama__static_k10.jsonl` | MATCH | 9000 values |
| `results/runs/triviaqa_llama__static_k15.jsonl` | MATCH | 9000 values |
| `results/runs/triviaqa_llama__static_k5.jsonl` | MATCH | 9000 values |
| `results/runs/triviaqa_qwen__abrag.jsonl` | MATCH | 9913 values |
| `results/runs/triviaqa_qwen__abrag_best.jsonl` | MATCH | 9913 values |
| `results/runs/triviaqa_qwen__abrag_tuned.jsonl` | MATCH | 10628 values |
| `results/runs/triviaqa_qwen__abrag_tuned_best.jsonl` | MATCH | 10628 values |
| `results/runs/triviaqa_qwen__gabrag.jsonl` | MATCH | 12708 values |
| `results/runs/triviaqa_qwen__gabrag_best.jsonl` | MATCH | 12708 values |
| `results/runs/triviaqa_qwen__gabrag_free.jsonl` | MATCH | 14904 values |
| `results/runs/triviaqa_qwen__gabrag_free_best.jsonl` | MATCH | 14490 values |
| `results/runs/triviaqa_qwen__static_k10.jsonl` | MATCH | 9000 values |
| `results/runs/triviaqa_qwen__static_k15.jsonl` | MATCH | 9000 values |
| `results/runs/triviaqa_qwen__static_k5.jsonl` | MATCH | 9000 values |
| `results/setup_check.json` | INFO | describes this computer (9 differences, first: cuda_available: true -> false) |
| `results/signal_auroc.json` | MATCH | 288 values |
| `results/signal_validation.json` | MATCH | 62 values (9 machine-dependent values differ, expected) |
| `results/stats.json` | MATCH | 3413 values |
| `results/summary.md` | MATCH | 94 values (12 machine-dependent values differ, expected) |
| `results/sweep.json` | MATCH | 13076 values |
| `results/traces/committed_hotpotqa_claude.jsonl` | MATCH | 5968 values |
| `results/traces/committed_hotpotqa_local.jsonl` | MATCH | 4942 values |
| `results/traces/committed_hotpotqa_ollama.jsonl` | MATCH | 8020 values |
| `results/traces/committed_triviaqa_claude.jsonl` | MATCH | 7678 values |
| `results/traces/ext_hotpotqa_llama.jsonl` | MATCH | 65000 values |
| `results/traces/ext_hotpotqa_llama.raw.jsonl` | MATCH | 28000 values |
| `results/traces/ext_hotpotqa_qwen.jsonl` | MATCH | 65000 values |
| `results/traces/ext_hotpotqa_qwen.raw.jsonl` | MATCH | 28000 values |
| `results/traces/ext_triviaqa_llama.jsonl` | MATCH | 39000 values |
| `results/traces/ext_triviaqa_llama.raw.jsonl` | MATCH | 16800 values |
| `results/traces/ext_triviaqa_qwen.jsonl` | MATCH | 39000 values |
| `results/traces/ext_triviaqa_qwen.raw.jsonl` | MATCH | 16800 values |
| `results/traces/paper_hotpotqa_qwen.jsonl` | MATCH | 13000 values |
| `results/traces/paper_hotpotqa_qwen.raw.jsonl` | MATCH | 5600 values |
| `web/data.json` | MATCH | 19519 values (36 machine-dependent values differ, expected) |
| `web/rows_hotpotqa_llama.json` | MATCH | 35400 values |
| `web/rows_hotpotqa_qwen.json` | MATCH | 35400 values |
| `web/rows_triviaqa_llama.json` | MATCH | 21240 values |
| `web/rows_triviaqa_qwen.json` | MATCH | 21240 values |
