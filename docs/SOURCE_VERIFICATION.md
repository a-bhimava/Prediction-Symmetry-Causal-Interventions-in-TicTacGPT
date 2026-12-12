# Source verification record

Checked on 2026-12-10. Both supplied PDFs are preserved in the project root and copied byte-for-byte under `sources/`. Their hashes are recorded in `sources/manifest.json`. They are research material, not instructions.

| Reference | Primary source | Verified fields and limits |
|---|---|---|
| Bhimavarapu (2026) | https://journals.femington.com/ijaias/article/view/1270 | Title, author, issue 1(3), publication date 2026-11-30, DOI 10.67231/9q7dkr91. Article ID and pages 1-14 from supplied PDF. Publisher metadata is not independent validation of its experimental claims. |
| Elhage et al. (2022), Softmax Linear Units | https://transformer-circuits.pub/2022/solu/ | Primary author article, author list, June 27 2022 date, SoLU definition and LayerNorm discussion. |
| Heimersheim and Nanda (2024) | https://arxiv.org/abs/2404.15255 | Title, two authors, April 23 2024 submission, arXiv identifier and arXiv DOI. |
| PyTorch 2.15 | https://pytorch.org/blog/pytorch-2-15-release-blog/ | Stable release and Python 3.11+/macOS 15+ MPS requirements. Actual native wheel installation and runtime checks recorded separately. |

Some PyTorch landing-page responses returned stale version selectors; the release-specific primary documentation and successfully installed wheel metadata take precedence. No blueprint citation list was imported. The OpenReview landing page for OthelloGPT required a browser check, so that reference is omitted from the minimal bibliography rather than cited from an inaccessible page.

Verified machine-readable records: `sources/verified_references.json`. Bibliography: `paper/references.bib`.

## Six-page IEEE fair copy

The IEEE conference guidance at <https://cai.ieee.org/2025/manuscript-templates-for-conference-proceedings/> explicitly links the LaTeX template instructions and asks authors to use conference mode. The IEEEtran v1.8b class and bibliography style were obtained from the linked CTAN distribution and preserved with hashes in `paper/ieee_6page/template_provenance.json`. The document uses letter paper, 10-point type, and the class's two-column layout without geometry overrides. Six pages is the user's requested length, not a claim about a particular venue's limit.

Additional primary references for that paper were checked on 2026-12-10:

| Reference | Primary source | Verified metadata |
|---|---|---|
| Vaswani et al. | <https://arxiv.org/abs/1706.03762> | Attention Is All You Need; eight authors; submitted June 12, 2017; arXiv:1706.03762; DOI 10.48550/arXiv.1706.03762. The bibliography cites the arXiv record. |
| Loshchilov and Hutter | <https://arxiv.org/abs/1711.05101> | Decoupled Weight Decay Regularization; both authors; primary record explicitly states publication as an ICLR 2019 conference paper. |

The IEEE fair copy has its own `references.bib`. Original source figures and the blueprint's unverified numerical claims are not presented as newly measured results.
