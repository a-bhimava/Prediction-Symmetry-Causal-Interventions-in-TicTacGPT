# Completed research and IEEE fair copy

Project root: `/Users/aditya/Documents/TicTacGPT_Upgrade_1`.

All requested computational stages completed. The package implements exact game enumeration, the model implementation, resumable training, exhaustive evaluation, matched causal interventions, controlled output-weight edits, and artifact-backed reporting. Three primary models each completed 40,000 updates. The final suite passed all 19 tests, including CPU/MPS agreement. There were 330 development settings per seed and 24 final policy comparisons per seed. The 1,000-update pilot is excluded from primary findings.

## Findings

- The exact continuation distribution is equivariant. Lowest-index argmax alone reduces action agreement to 67.12%; 968 nonwinning moves with continuation count one refute the converse of the immediate-win/count-one implication.
- Final matched replacement effects have the predicted directions in all three seeds and exceed absolute matched-position and disjoint-component control effects. This supports selective causal influence under the tested protocol, with remaining matching confounds and no claim of a uniquely necessary or complete circuit.
- Reversing eight selected MLP output vectors per model raises final-partition immediate-win selection from 21.01% to 95.99% on average: +74.98 percentage points, sample SD 1.09 across three models. Each targeted edit exceeds all 20 separately tuned random controls for its seed.
- Targeted edits preserve zero invalid selected actions and 100% terminal accuracy on the enumerated final and global domains. Continuation KL increases. Random-opponent win probabilities and average arbitrary-position best-response values improve; exact best-response play from the empty board still defeats every model in both roles.
- The output-scaling baseline transfers poorly in seed 2 and yields 58.88% invalid selected actions on final nonterminal boards. This unfavorable control remains in the paper and raw results.

These are three training replications, not thousands of independent model replications. Final intervention partitions were in base-model training support. Exact finite-domain evaluation removes domain-sampling error, not training uncertainty or matching confounds.

## Deliverables

The curated paper is titled **Prediction, Symmetry, and Causal Interventions in a Tic-Tac-Toe Transformer**. Its background explicitly identifies the preceding TicTacGPT paper and the new contributions; the prior paper is reference [7], following IEEE citation order.

- Six-page conference-format PDF: `paper/ieee_6page/fair_copy.pdf`.
- Editable LaTeX: `paper/ieee_6page/fair_copy.tex`, with numerical inputs in `generated/`, bibliography, IEEEtran files, and vector figures in the same folder.
- Standalone editable source bundle: `paper/ieee_6page/editable_source.zip`.
- Plain-text reading copy: `paper/ieee_6page/fair_copy.txt`. The PDF remains the typeset reference for equations and tables.
- Vector figures: `paper/ieee_6page/figures/` (PDF and SVG).
- Full computational manuscript: `paper/manuscript.md` and `paper/manuscript.tex`. Its longer PDF is separate from the curated six-page fair copy.
- Raw measurements and checkpoints: `runs/seed_0/`, `runs/seed_1/`, and `runs/seed_2/`; each includes `final.pt`, `evaluation/`, `causal/`, and `edits/`.
- Exact audit, benchmarking, test gates, freeze records, and provenance: `results/`.
- Numerical verification: `paper/ieee_6page/generated/fair_copy_validation.json`; PDF checks: `paper/ieee_6page/pdf_validation.json`; page review: `paper/ieee_6page/visual_review.json`.

The IEEEtran class is unmodified and uses conference mode, US Letter, 10-point type, and its default two-column geometry. Six pages includes references, five tables, and three figures. This is not a claim of acceptance by a venue or formal IEEE certification.

## Reproduce or resume

```sh
cd /Users/aditya/Documents/TicTacGPT_Upgrade_1
.venv/bin/python -m tictacgpt run-all --config configs/main.yaml --resume
.venv/bin/python scripts/build_ieee_paper.py
```

The first command checks and reuses completed stage artifacts; its completed-state resume path was executed successfully. A fresh experiment requires a clean output directory with the same source/configuration and pinned environment; do not overwrite the preserved primary runs. The second command rechecks raw measurements, recomputes published gameplay from saved actions, regenerates the paper, and requires exactly six pages.

To compile the preserved editable paper without reading the experimental dataset:

```sh
cd /Users/aditya/Documents/TicTacGPT_Upgrade_1/paper/ieee_6page
tectonic fair_copy.tex --keep-logs
```

The full setup and pinned dependencies are documented in the project README and `requirements.lock.txt`. New PDF builds must be checked and visually reviewed because changing text or package versions can change pagination.

## Reporting correction and completion limits

A post-experiment reporting optimization cached compressed arrays before sorting failure cases. It changed no scientific code or experimental output; all 32 experimental stage artifact hashes remained identical, and all 19 tests passed again. The old source, manifest, and test gate are archived. See `results/source_amendments.json` and `docs/DECISIONS.md`.

No computational stage remains blocked. The fair copy and source bundle are included in the GitHub release. Any Zenodo DOI should be verified against its published record.
