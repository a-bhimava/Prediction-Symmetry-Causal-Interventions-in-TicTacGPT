# TicTacGPT follow-up release files

The six-page manuscript is `fair_copy.pdf`; `editable_source.zip` contains its
LaTeX source, bibliography, generated tables, and vector figures.

`research_code_and_checkpoints.zip` contains the implementation, pinned
dependencies, frozen configuration, unit tests, exact-domain data, the three
40,000-update final checkpoints, selection records, summary results, and paper
verification metadata. The 231 primary-seed per-history result arrays and small
builder metadata are in `full_arrays/seed_{0,1,2}_arrays.zip`. These ZIP files
are tracked with Git LFS and are also attached to GitHub releases.
`full_arrays/full_arrays_manifest.json` records SHA-256 checksums for each
archive and its contents. The 5.2 GB of intermediate activation and pilot caches
are excluded. The paper's evidence builder needs the arrays; the saved LaTeX
source can be compiled without them.

To restore the arrays from a Git LFS checkout, run `git lfs pull`, then extract
the three archives at the repository root. Their entries use project-relative
paths such as `runs/seed_0/evaluation/...`. Verify archive checksums against
`full_arrays/full_arrays_manifest.json` before extraction.

The software uses the MIT License (`LICENSE`). The new paper, figures, results,
and checkpoints use CC BY 4.0 (`CONTENT_LICENSE.md`). The supplied earlier-paper
and blueprint PDFs and the third-party IEEEtran files retain their own licenses;
the former are excluded from the release. The paper cites the earlier paper as
reference [7] and Zhang and Wang's attribution-patching study as reference [10].

The manuscript predates the GitHub release and does not assert a repository or
Zenodo DOI. Add a verified DOI after Zenodo assigns one, then rebuild and visually
inspect the PDF before using that revised copy for submission.
