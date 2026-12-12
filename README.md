# Prediction, Symmetry, and Causal Interventions in a Tic-Tac-Toe Transformer

What does a transformer learn when it predicts moves from complete Tic-Tac-Toe games? And can changing a small part of its computation make it choose better moves? This repository contains the six-page paper, code, trained models, exact game audit, and per-history measurements behind our answers.

This is a follow-up to [our earlier TicTacGPT study](https://doi.org/10.67231/9q7dkr91). We built and trained a one-layer, 204,301-parameter model across three random seeds, then evaluated every legal game history. Tic-Tac-Toe is small enough to calculate the training target and optimal play exactly, so we can compare prediction, symmetry, and strategy without sampling the game tree.

**Start with the [paper](release/fair_copy.pdf)** for the research argument and figures. The [editable LaTeX](paper/ieee_6page/fair_copy.tex), [claims ledger](docs/CLAIMS_LEDGER.md), and [experiment protocol](docs/PROTOCOL.md) provide the details behind it.

## Main findings

- **A good prediction target can favor a poor move.** The training target reflects how often a move appears among complete legal games. On 75.66% of boards with an immediate win, none of the winning moves is a most likely move under that target. The three trained models achieve 94.67% mean tie-aware top-1 accuracy against the target, yet select an immediate win on only 16.93% of eligible boards when boards are weighted equally.
- **Symmetric probabilities can produce asymmetric choices.** The exact target respects all eight board rotations and reflections. Its deterministic lowest-index tie-breaker agrees with transformed choices only 67.12% of the time. This gap comes from tied maxima; on boards with a unique most likely move, agreement is 100%.
- **A small, controlled edit substantially improves win selection.** Replacing selected MLP activations with matched no-win donors changes the preference for winning moves in the predicted direction; reverse replacement changes it in the opposite direction in all three models. Reversing eight selected output vectors per model raises immediate-win selection on the final intervention partition from 21.01% to 95.99% on average, a **74.98 ± 1.09 percentage-point gain** across the three seeds. Each targeted edit beats all 20 separately tuned, magnitude-matched random controls for that seed.
- **The gain matters in play, with a measurable trade-off.** Against a uniformly random opponent from the empty board, mean win probability rises from 47.57% to 96.61% as X and from 28.85% to 66.88% as O. The edits also increase divergence from the original continuation target. An exact best-response opponent can still defeat every edited model from the empty board in either role.

The matched interventions show a reproducible causal effect for the selected components; whether they form a complete circuit remains an open question. The final partition tests whether intervention choices transfer across board symmetry classes. All boards were in the base models' training support, and the reported variation comes from three independently trained models.

## What is in the repository

| Path | Contents |
| --- | --- |
| [release/fair_copy.pdf](release/fair_copy.pdf) | Six-page IEEE-format paper. |
| [paper/ieee_6page/](paper/ieee_6page/) | Editable manuscript, bibliography, vector figures, and generated numerical checks. |
| [src/tictacgpt/](src/tictacgpt/) and [configs/main.yaml](configs/main.yaml) | Model, exact-game code, experiment pipeline, and frozen training configuration. |
| [runs/](runs/) and [results/](results/) | Three final checkpoints, selection records, summaries, audit, and provenance. |
| [release/full_arrays/](release/full_arrays/) | All 231 primary-seed per-history result arrays in three Git LFS ZIPs, plus SHA-256 checksums. |
| [docs/](docs/) | Protocol, implementation decisions, claim-by-claim evidence, and execution notes. |

The 5.2 GB of intermediate activation and pilot caches are excluded; the retained arrays and checkpoints cover the paper's evidence builder. The [release guide](release/README.md) explains the archive contents and how to restore them.

## Explore and reproduce

Install Git LFS before cloning if you want the full arrays. With Python 3.11 available:

```sh
git clone https://github.com/a-bhimava/Prediction-Symmetry-Causal-Interventions-in-TicTacGPT.git
cd Prediction-Symmetry-Causal-Interventions-in-TicTacGPT
git lfs pull
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m tictacgpt audit
.venv/bin/python -m pytest -q
```

The exact audit and tests run without retraining. To regenerate the paper's numerical inputs from the saved results, restore the per-history arrays at the repository root and run the builder:

```sh
for seed in 0 1 2; do unzip -n -q "release/full_arrays/seed_${seed}_arrays.zip" -d .; done
.venv/bin/python scripts/build_ieee_paper.py
```

The [paper build guide](paper/ieee_6page/README.md) lists its LaTeX requirements and verification gates. To rerun training and every downstream analysis instead, use `.venv/bin/python -m tictacgpt run-all --config configs/main.yaml --resume`; this is a substantial compute run. Tested dependency versions are pinned in [requirements.lock.txt](requirements.lock.txt). The original experiments used Python 3.11.18 on an Apple M1, with the CPU backend selected by a measured benchmark.

This follow-up adds a fully specified implementation, frozen checkpoints, and inspectable measurements to the earlier study. Software is under the [MIT License](LICENSE); the new paper, figures, results, and checkpoints are under [CC BY 4.0](CONTENT_LICENSE.md).
