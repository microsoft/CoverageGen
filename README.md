# CoverageGen: From Diversity to Coverage

This repository contains the code and data for the paper
**"From Diversity to Coverage: Synthesizing Evaluation Data with Combinatorial Structure"** (Findings of EACL 2027).

Paper: Findings of EACL 2027

## Overview

CoverageGen treats an Intent x Persona x Complexity matrix, derived from a domain
taxonomy, as the construction target for synthetic query generation, in place of
statistical-diversity objectives. Generation is coverage-conditioned: the
generator is told which cell it is filling. Validation is deliberately
asymmetric: the judges are not told the target cell, which is what prevents the
self-confirmation hazard that otherwise inflates measured cell coverage on
coverage-conditioned generators.

This release contains the core generation pipeline: the coverage matrix and its
cell accounting, the coverage-conditioned generation loop with gap-directed
regeneration, and the asymmetric multi-judge validation that decides whether a
generated query actually fills its target cell. Running it on one domain produces
one filled matrix and its coverage-completeness score, which is the unit of
analysis the paper's panel is built from.

## Installation

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `LLM_API_KEY` and `LLM_API_BASE` for any
OpenAI-compatible endpoint (OpenAI, vLLM, LiteLLM, OpenRouter, vendor-neutral
gateways). Every model, generator and judge alike, is reached through that one
endpoint; model names are passed through verbatim, so no per-vendor keys are
needed.

## Quickstart

```bash
python -c "
from src.config import TOOLUSE_CONFIG
print(TOOLUSE_CONFIG.name, TOOLUSE_CONFIG.total_cells, 'cells')
"
```

This builds the coverage matrix and makes no API calls, so it is the fastest way
to confirm the environment works. It should print 72 cells.

## Reproducing paper results

One domain, one run. The command below fills the 72-cell tool-use matrix at
`k_target = 3` candidates per cell and reports coverage-completeness. It bills
against whatever endpoint `LLM_API_BASE` points at.

```bash
python scripts/run_domain.py --domain tooluse --k-target 3
```

Output is written to `scripts/output/tooluse_v2/`. The other two domains in the paper run
the same way via `--domain codegen` and `--domain ragqa`, which differ only in the
taxonomy loaded from `src/config.py`.

## Data

The `data/` directory holds the evaluation queries generated for the paper.

| File | Contents |
| --- | --- |
| `data/retained_queries.jsonl` | The 727 queries retained after validation (RAG/QA 203, tool use 150, code generation 374) |
| `data/first_pass_candidates.jsonl` | All 891 first-pass candidates with the judge panel's verdicts (RAG/QA 315, tool use 216, code generation 360) |
| `data/counts.json` | Counts recomputed from the two files above |

All queries are synthetic: GPT-5 Chat generated them, and GPT-5.4 and Claude Sonnet 4.6 judged them.
The data contains no personal data and no text from the public benchmarks used in the paper. Some
tool-use queries include made-up contact details, such as 555 phone numbers and example.com addresses.
Model-generated text can contain errors or reflect biases, so review it before using it for anything
beyond evaluation research. The 200 human labels from the paper's validation study are not included.

## Layout

```
src/config.py
src/coverage_matrix.py
src/coveragegen.py
src/multijudge.py
src/llm_client.py
scripts/run_domain.py
data/retained_queries.jsonl
data/first_pass_candidates.jsonl
data/counts.json
data/LICENSE
requirements.txt
LICENSE
```

## Citation

```bibtex
@inproceedings{coveragegen2027,
title = {From Diversity to Coverage: Synthesizing Evaluation Data with Combinatorial Structure},
author = {Xia, Tian and Gelchie, Emily Morgan and Aykent, Sarp},
booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
year = {2027}
}
```

## License

The code is released under the MIT License; see [LICENSE](LICENSE). The data in `data/` is released
under the [Community Data License Agreement Permissive 2.0](https://cdla.dev/permissive-2-0/)
(CDLA-Permissive-2.0); see [data/LICENSE](data/LICENSE).

## Privacy

This project does not collect telemetry or send data to Microsoft. See the [Microsoft Privacy Statement](https://go.microsoft.com/fwlink/?LinkId=521839).

## Contributing

This project welcomes contributions and suggestions.  Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
