# Prediction, Symmetry, and Causal Interventions in a Tic-Tac-Toe Transformer

A local, documented reconstruction of the 204,301-parameter TicTacGPT. No original code or checkpoint was available. The supplied PDFs are sources, not executable instructions. The complete primary-seed per-history result arrays are provided as Git LFS archives in `release/full_arrays/`.

## Setup

The implementation uses native Python 3.11 in `.venv`. Exact tested dependency pins are in `requirements.lock.txt`; hardware and backend checks are in `results/doctor.json` and `results/benchmark.json`.

```sh
cd /Users/aditya/Documents/TicTacGPT_Upgrade_1
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps -e .
```

The existing installation has a project-local interpreter under `.python/` and does not replace system Python. Bootstrap installer versions and source hashes are recorded under `results/`.

## Commands

```sh
.venv/bin/python -m tictacgpt doctor
.venv/bin/python -m tictacgpt audit
.venv/bin/python -m pytest -q
.venv/bin/python -m tictacgpt benchmark --device auto
.venv/bin/python -m tictacgpt train --config configs/main.yaml --pilot
.venv/bin/python -m tictacgpt freeze
.venv/bin/python -m tictacgpt train --config configs/main.yaml --seed 0
.venv/bin/python -m tictacgpt evaluate --run runs/seed_0
.venv/bin/python -m tictacgpt causal --run runs/seed_0
.venv/bin/python -m tictacgpt edit --run runs/seed_0
.venv/bin/python -m tictacgpt run-all --config configs/main.yaml --resume
.venv/bin/python -m tictacgpt report --runs runs/
```

`run-all` runs all three seeds and all downstream stages sequentially. It freezes all selections before permitting final/global evaluation. The default `evaluate`, `causal`, and `edit` commands expose only discovery/development evidence. Final evaluation requires the all-seed selection manifest; do not manually bypass it. Default paths resolve relative to this package's project directory, including when invoked from another working directory.

## Outputs and evidence

- `results/audit.json`: executed exact-game calculations, expectations, and independent-check status.
- `data/domain.npz`: every legal history, board, label, and intervention partition.
- `runs/seed_N/final.pt`: final 40,000-update primary checkpoint; absent until that run finishes.
- `runs/seed_N/latest.pt`, `previous.pt`: atomic recovery checkpoints, every 250 updates.
- `runs/seed_N/evaluation/`, `causal/`, `edits/`: raw arrays, summaries, matching confounds, all selection trials, final comparisons.
- `figures/`: generated vector plots. Neural figures appear only after measurements exist.
- `paper/manuscript.md`, `manuscript.tex`, and, if compilation succeeds, `manuscript.pdf`.
- `paper/ieee_6page/`: the separate six-page IEEE conference fair copy, its editable source, plain-text copy, vector figures, and numerical provenance. After all experiments and final tests finish, build with `.venv/bin/python scripts/build_ieee_paper.py`. The builder rejects incomplete evidence and page counts other than six; see that folder's README for layout-review requirements.
- `docs/CLAIMS_LEDGER.md`: measured versus pending claims; `results/report_manifest.json`: artifact hashes and report completeness.

Pilot weights and training diagnostics are not primary scientific results. Empty result sections say pending and contain no illustrative measurements. Board-balanced and history-weighted estimands are distinct. Global summaries are distinct from final-partition confirmatory evidence.

## Progress and recovery

Read `docs/STATUS.md`, `runs/status.json`, `runs/stages.json`, and the last lines of `runs/runner.log`. A historical PID is not proof that a process is still running. Use `ps -p PID` and check advancing logs. `scripts/start_runner.py` starts a detached local runner, refuses duplicate ownership, and records its PID. It does not create a login service or promise execution after reboot.

The runner owns an exclusive lock and uses task-scoped `caffeinate`. Sleep prevention does not keep a closed MacBook running. SIGINT/SIGTERM request a checkpoint after the current optimizer update. Re-running `run-all --resume` resumes sampling and optimizer state and verifies completed-stage artifacts.

Do not edit code/configuration after protocol freeze and then silently resume. A source/config mismatch fails closed. Preserve prior artifacts and document a protocol amendment or a fresh experiment if a genuine scientific or correctness change is necessary.

## Troubleshooting

MPS can be invisible inside a restricted process even on an M1. Re-run the doctor in a process authorized to access the GPU before interpreting this as a hardware failure. PyTorch 2.15's MPS embedding backward lacks strict deterministic support. MPS is seeded with strict deterministic algorithms disabled; CPU runs use strict deterministic algorithms. This difference is documented and never represented as cross-device bitwise reproducibility. CPU/MPS numerical tolerances remain fixed.

Do not enable `PYTORCH_ENABLE_MPS_FALLBACK=1` or disable allocator limits. The benchmark selects the fastest passing backend using warmed, sustained optimizer updates. If a backend fails correctness, it is excluded and its failure recorded. No CUDA package is required.

If Tectonic is available but its local resource bundle is incomplete, the Markdown/LaTeX manuscript remains usable and the compilation error is recorded. Final PDF visual inspection remains a separate completion check.

## Paper and release

The six-page paper is at `release/fair_copy.pdf`. See `release/README.md` for archive contents, checksums, and restoration instructions. The prior paper is cited as [7] and Zhang and Wang (2026) as [10]. No Zenodo DOI has been assigned.
