# Experiment and selection protocol

Protocol version 1. This text is the specification; `results/protocol_freeze.json` records when its configuration/source passed the pilot gates and became frozen. Until that manifest exists, primary training is prohibited. Any amendment must preserve the previous record.

## E0: exact domain

X starts, turns alternate, occupied squares cannot be replayed, and play stops immediately on a winning line/full board. Memoized board recursion and a separate history traversal with independently written terminal logic must match all supplied checks. Continuation targets count complete suffix games. Uniform-legal and uniform-over-all-minimax-optimal actions are exact reference distributions. Deterministic deployment uses lowest token ID; tied minimax optima are never discarded from probability metrics.

## E1: training

One architecture; seeds 0,1,2; 40000 updates; 512 games/update sampled uniformly with replacement from all 255168 games. Valid-token-normalized cross entropy and specified AdamW settings. A 1000-update seed-10000 pilot is separate. Pilot must learn below the exact constant marginal-token entropy on a fixed 4096-game diagnostic sample, have finite gradients, and pass resume/accumulation tests. The diagnostic sample is not held out from training support. Warm up each benchmark, then measure five sustained minutes on CPU (one/four threads) and MPS, if numerically valid. Use the fastest passing device/microbatch; preserve the objective and effective batch.

## Partition and access policy

Canonical D4 board IDs are sorted, shuffled with Python Random seed 271828, then assigned 459/153/153 classes to discovery/development/final. Every history and orientation stays in its board class's partition. Terminal classes are included. Base training uses all classes. Final results are held out only from intervention selection. All three seeds' selection/checkpoint hashes must be frozen before final/global neural evaluation is enabled.

## E2: estimands

Primary policy: lowest-index argmax over 13 tokens. Occupied moves and premature specials lose immediately during gameplay. Legal-mask diagnostics are separately labeled. Measure KL(target||full distribution), tie-aware top-1, raw optimal-action mass, optimal selected action, winning-action selection on boards with a winning action, occupied/special mass, invalid selections, terminal accuracy, EqTV, and hard-argmax symmetry split by exact ties. Board balance averages histories within each board before averaging boards. Report history weights, ply, role, and within-board history dispersion. Full histories, including terminal histories, are evaluated.

EqTV permutes every move in the input history and the move outputs; specials remain fixed. Exact best responses use the full history tree for each role. From-start results and arbitrary-position values are separate. Random-opponent W/D/L is integrated exactly, not sampled.

## E3: selection and causal tests

Use only discovery data to rank each seed's 512 neurons. A source has an immediate win; a donor has none, has equal ply/player, and leaves every source winning square legal. Donors share the partition. Lexicographic matching minimizes occupancy-mask difference, board Hamming distance, minimax-X-value difference, then board tuple. A second matched no-win board supplies the position control. Match histories by preserving common same-player squares and mapping changed squares in sorted order; reject any illegal history. Keep at most eight histories per source board with fixed seed 271828+board ID. Exclusions, changed features, and residual confounds are saved.

Measure the W-vs-all-other-token log-sum-exp contrast, total probability on W, selected winning action, all logit deltas, and unrelated probability changes. Multiple winning moves form one target set. For post-internal-LayerNorm z, the prediction is positive source contrast change under no-win donor replacement and negative corresponding-square contrast change under reverse replacement. Rank by board-balanced mean of half the forward-minus-reverse contrast change. Positive scores form nested groups up to sizes 1,4,8; ties use neuron index. If no score is positive, use the empty identity group.

Validate each group with bidirectional replacement, zero ablation, same-partition/same-ply resampling, unrelated magnitude-matched components, and no-win position controls. Final tests reuse discovery groups without reranking. Directional consistency and target selectivity relative to controls are necessary for a suppression interpretation. Correlation, decodability, or a large nonselective effect alone is insufficient. Failure of this search does not prove circuit absence.

## E4: controlled edit

Scale each selected output vector by one of [-1,0,0.5,1,1.5], leaving its output bias unchanged. The maximal targeted tuning budget is 3 groups x 5 scales = 15 settings. Select by development board-balanced immediate-win selection, then lower invalid selections, lower KL, smaller group, scale closest to one, scale, and component IDs. Identity is eligible; no final tuning.

Twenty random-control banks use seed 314159+training seed. Random neurons are sampled without replacement inside each bank and exclude targeted neurons. Match output L2-norm deciles, with nearest-decile fallback if exhausted. Each bank provides the same nested group sizes and tuning budget. Output baseline rescales centered nine-move logits, leaving specials fixed, using [-1,-.75,-.5,-.25,0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3]. The rule-informed heuristic conditions on the exact winning set if nonempty; otherwise it preserves raw output. Its rule access is explicit and KL may be infinite.

The primary edit outcome is the difference in final-partition board-balanced immediate-win selection. Required collateral outcomes: invalid actions, minimax-optimal mass, exact best-response values, terminal prediction, and original-task KL. Global summaries are separately labeled. Report every random replicate and every training seed, plus three-seed mean, sample SD, and range. Boards are not model-training replications. No claim of overall strategic improvement follows from immediate-win improvement alone.

## Completion and deviations

All failed gates and unfavorable seeds remain saved. Final fixed-budget checkpoints are primary. Finite-domain exactness does not remove training uncertainty. Raw artifacts generate all plots and tables; missing evidence is explicitly pending. Local-only execution is authorized; publishing/outreach and additional model families are excluded.
