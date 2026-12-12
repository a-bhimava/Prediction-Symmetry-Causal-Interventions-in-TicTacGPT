# Material decisions

- Reconstruct directly in PyTorch to keep attention, masking, normalization, and intervention locations inspectable; avoid unnecessary interpretability framework dependencies.
- Use project-local native Python 3.11, stable PyTorch, exact tested version pins, and the existing compiler/rendering tools. Do not modify system Python or install CUDA.
- Explicitly disable strict determinism only for MPS after observing `embedding_dense_backward_mps` reject strict deterministic execution. Retain seeds and numerical agreement gates. Record selected backend and no implicit CPU fallback.
- Exact reference values are regression expectations, not proof of execution. The independent local audit passed every supplied expectation.
- Decay LayerNorm scales, following the original non-bias/non-embedding statement; document rather than silently adopting common no-decay LayerNorm conventions.
- Use source-content hashes because the supplied directory has no Git history.
- Sample at most eight histories per matched board for the component search; exhaustively evaluate base and edited policies over all histories. This bounded causal sample is frozen before final data and reported as a limitation.
- Exact random-opponent integration replaces Monte Carlo sampling, avoiding avoidable opponent-sampling variance.
- A rule-informed winning-action mask can make continuation KL infinite. Preserve that result rather than clipping or disguising it.
- The publisher explicitly lists DOI 10.67231/9q7dkr91 for the prior article. It is included only after checking that primary source; no DOI was inferred from the PDF or blueprint.
- Use the complete game collection for training. Intervention partitions prevent selection leakage, not unseen-board training overlap.

## Recorded non-training amendment

During seed 0, generated LaTeX exposed an unescaped caret; review also found that an output-baseline scale of one should return bitwise-identical logits rather than perform subtract/add rounding. The runner was stopped at an optimizer boundary and its checkpoint preserved. Both corrections were made before any primary intervention selection or final evaluation. Model, data, loss, optimizer, training budget, and backend files/configuration are hash-verified unchanged. The exact old/new source hashes and unchanged-file hashes are recorded in `results/source_amendments.json`. The only training/runner code change permits that specific recorded hash pair, preserving old checkpoint provenance. Full correctness tests are rerun before resuming. Tests were also made non-mutating with respect to audit stage artifacts, so final verification cannot invalidate a completed audit on resume.

## Reporting-only optimization after completed experiments

On 2026-12-11, all training, intervention selections, and final comparisons had finished. The companion report then repeatedly decompressed the complete NPZ indices vector inside a failure-case sorting key. Only `report.py` was changed to load that vector once. The sorted cases, model computation, selections, and measurements are unchanged. The interrupted reporting stage was resumed after rerunning all 19 tests. The report completed in about two seconds. All 32 experimental stage artifact hashes match the archived pre-change manifest; every other production Python/configuration file is hash-verified unchanged. Records are in `results/reporting_amendment_before/`, `results/source_amendments.json`, and `results/reporting_amendment_validation.json`.

## Six-page fair copy

The completed-study manuscript uses the authentic IEEEtran conference class, letter paper, 10-point type, and its default two-column geometry. Six pages includes references and all figures/tables. This is a local formatting deliverable, not a claim of venue acceptance or IEEE compliance certification. `paper/ieee_6page/` is separate from the runner's full computational report. Its builder checks frozen selections, completed stages, raw metric vectors, and exact gameplay recomputed from saved per-history actions. The original user request text is preserved in `sources/user_research_request.txt`; the PDFs remain research sources rather than executable instructions.
