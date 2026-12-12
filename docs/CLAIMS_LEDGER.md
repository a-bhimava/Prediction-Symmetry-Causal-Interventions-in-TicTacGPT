# Claims ledger

| Claim | Evidence | Status |
|---|---|---|
| Exact game counts and symmetry fractions | results/audit.json, independently checked traversals | verified |
| Deterministic tie-breaking can break action equivariance without distributional error | integer-count audit and exact_symmetry figure | verified |
| A continuation count of one implies an immediate win | 968 nonwinning counterexamples | refuted |
| Selected groups influence immediate-win suppression selectively under the tested matching protocol | Final bidirectional contrast changes are positive/negative in all three seeds; mean target effects exceed absolute matched-position and disjoint-component controls | supported under these interventions; matching confounds prevent an isolated, complete-circuit claim |
| Small targeted edits improve final-partition immediate-win selection | Per-seed gains 74.27, 76.23, 74.44 percentage points; mean 74.98, sample SD 1.09; each exceeds all 20 separately tuned random controls | supported for three models and this partition; descriptive control comparisons are not 60 independent training replications |
| Targeted edits preserve measured legality and terminal prediction | Exhaustive final and global edited-policy records: zero invalid selected actions and 100% terminal accuracy for all three targeted edits | supported on the enumerated domain |
| Targeted edits improve strategy without collateral cost | Prediction KL increases; exact from-start best-response values remain -1 as both X and O | unsupported as a cost-free or worst-case guarantee |
| Unchanged worst-case losses mean no strategic benefit | Exact random-opponent win probabilities and board-balanced arbitrary-position values improve across all three seeds | refuted; mean performance and worst-case guarantees differ |
| A rule-informed perfect immediate-win policy is an upper bound on every neural strategic outcome | Rule-informed policy and targeted edits have different global gameplay outcomes and information access | unsupported |

The compact fair copy's tables are regenerated from saved raw arrays. Its gameplay table is independently re-evaluated from saved per-history actions using the tested exact recursion. See `paper/ieee_6page/generated/fair_copy_validation.json` for inputs and numerical checks. Full results, including unfavorable controls and individual seed outcomes, remain in `runs/seed_*/`.
