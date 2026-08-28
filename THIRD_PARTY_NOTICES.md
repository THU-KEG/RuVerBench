# Third-Party Notices

RuVerBench is assembled from original contributions and materials derived from
publicly released benchmark sources. This file records the source links and the
provenance mapping used by the packaged data.

## Source map

| In-repository records | Source | Link | Terms shown by source distribution |
|---|---|---|---|
| `DRB2_*` records in `data/benchmark/` and `data/strategy_fixed20_subset/` | DeepResearch-Bench-II | <https://github.com/imlrz/DeepResearch-Bench-II> | Per-task source terms; see the upstream [`DATA_LICENSE`](https://github.com/imlrz/DeepResearch-Bench-II/blob/main/DATA_LICENSE) |
| `RB_*` records in `data/benchmark/` and `data/strategy_fixed20_subset/` | ResearcherBench | <https://github.com/GAIR-NLP/ResearcherBench> | Publicly released by the authors; retain attribution and provenance |
| `RR_*` records in `data/benchmark/` and `data/strategy_fixed20_subset/` | ResearchRubrics | <https://huggingface.co/datasets/ScaleAI/researchrubrics> | MIT in the source distribution |
| AgenticCoding files in `data/benchmark/` and `data/strategy_fixed20_subset/` | OctoBench | <https://huggingface.co/datasets/MiniMaxAI/OctoBench> | MIT in the source distribution |

## License scope

- The root `LICENSE` applies to the RuVerBench code.
- The CC BY-NC 4.0 notice in `DATA_LICENSE.md` applies to original RuVerBench
  contributions only.
- Upstream source content remains subject to the terms of its source release.
- Please cite RuVerBench and the relevant upstream datasets and papers.

When redistributing material from a source distribution marked MIT, retain the
copyright and license notices provided by that source distribution. The source
links above identify the distributions used for the packaged benchmark.

## Suggested upstream citations

Please cite the canonical paper for each source together with RuVerBench when
using the corresponding records:

- DeepResearch-Bench-II (Li et al., 2026):
  [paper](https://arxiv.org/abs/2601.08536)
- ResearcherBench (Xu et al., 2025):
  [paper](https://arxiv.org/abs/2507.16280)
- ResearchRubrics (Sharma et al., 2026):
  [paper](https://openreview.net/forum?id=ErnvfmSX0P)
- OctoBench (Ding et al., 2026):
  [ACL 2026 paper](https://aclanthology.org/2026.acl-long.269/)

The `RB_*` records retain attribution to ResearcherBench and provenance to its
public source release. No additional license is asserted over the upstream
ResearcherBench fields.

The judge runners under `code/run_judges/` use RuVerBench runtime, parsing, and
output-writing code. Their prompt protocol and domain schemas follow the public
evaluation implementations associated with ResearcherBench and OctoBench, with
the corresponding source projects cited above. The released prompt templates
preserve the experimental protocol used in the previous release.
