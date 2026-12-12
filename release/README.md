# TicTacGPT follow-up release files

The six-page manuscript is `fair_copy.pdf`; `editable_source.zip` contains its
LaTeX source, bibliography, generated tables, and vector figures.

`research_code_and_checkpoints.zip` contains the implementation, pinned
dependencies, frozen configuration, unit tests, exact-domain data, the three
40,000-update final checkpoints, selection records, summary results, and paper
verification metadata. The complete per-history arrays and all control-policy
arrays remain in the project `runs/` directory (about 7 GB) and are **not** in
this compact archive. Accordingly, the paper's full evidence builder needs
those local arrays or a later full data deposit; the saved LaTeX source can be
compiled without them.

The software uses the MIT License (`LICENSE`). The new paper, figures, results,
and checkpoints use CC BY 4.0 (`CONTENT_LICENSE.md`). The supplied earlier-paper
and blueprint PDFs and the third-party IEEEtran files retain their own licenses;
the former are excluded from the release. The paper cites the earlier paper as
reference [7] and Zhang and Wang's attribution-patching study as reference [10].

No GitHub repository or Zenodo DOI is asserted in the manuscript. Add verified
links after making those deposits, then rebuild and visually inspect the PDF.
