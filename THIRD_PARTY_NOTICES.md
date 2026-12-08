# Third-party notices

This project's own code and documentation are MIT-licensed (see `LICENSE`). The following
third-party material is used but **not** redistributed in this repository, and keeps its own licence.

| Material | Use | Licence | Source |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (Alibaba Cloud / Qwen team) | Base model, downloaded at training time. The fine-tuned derivatives (LoRA adapter, GGUF) are released under CC BY-SA 4.0 (owner decision D3, 2026-12-08); the base model itself stays Apache-2.0, and its licence and attribution go with every derivative | Apache-2.0 (verified on the model card and LICENSE file, 2026-11-25) | https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct |
| Spider 1.0 (Yu et al., 2018) | Training data and evaluation benchmark, downloaded by script, never committed | CC BY-SA 4.0 (re-verified before download at SQL-2) | https://yale-lily.github.io/spider |

**Redistributed in this repository:** the official Spider evaluator (`evaluation.py`,
`process_sql.py`, `exec_eval.py`, `parse.py`) from https://github.com/taoyds/test-suite-sql-eval at
commit `e97acc546ecbee8fa27fa8dbf025ef61493a876c`, Apache-2.0, copied unmodified with its `LICENSE`
into `src/text2sql/eval/spider_official/` (adapter: `src/text2sql/eval/official.py`).
`data/manifest.json` and `data/stats.json` contain Spider example IDs, database names and
statistics derived from Spider (CC BY-SA 4.0, Yu et al., 2018), shared under the same licence.

The toy bookstore database in `src/text2sql/spike/data/` was written for this project.

## Release licence verification (SQL-6 step 2a, 2026-12-08)

Checked before any Hugging Face upload (design §15.3, step 2a). Each entry records the source, the
revision checked, and the licence text found. No licence was assumed.

| Material | Revision checked | Source checked (2026-12-08) | Finding |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (base model) | `2e1fd397ee46e1388853d2af2c993145b0f1098a` (the revision every SQL config pins) | `https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/raw/<rev>/LICENSE` and `README.md` | Model card front matter: `license: apache-2.0`. `LICENSE`: Apache License 2.0, appendix "Copyright 2024 Alibaba Cloud" (file SHA-256 `832dd9e00a68dd83…`). No `NOTICE` file at this revision (HTTP 404). No extra use conditions on the card. |
| Spider 1.0 (training data and benchmark) | Dataset page as served on 2026-12-08 | `https://yale-lily.github.io/spider` | "Download a copy of the dataset (distributed under the CC BY-SA 4.0 license)", linking `https://creativecommons.org/licenses/by-sa/4.0/legalcode`. |
| Training inputs | `configs/sql3_sft.yaml`, `configs/sql4_grpo.yaml`, design §12.1 | Repository | SFT used the 6,514 Spider train questions only, and design §12.1 states that no API output is used. GRPO sampled its prompts from Spider train, with an execution reward against Spider gold queries. No Gemini or Groq output appears in either training config. |
| llama.cpp (GGUF conversion and inference) | `0c1e57098bba43ac29e6e3b677cdceebdd22334f` (bundled in llama-cpp-python 0.3.36) | `https://raw.githubusercontent.com/ggml-org/llama.cpp/<commit>/LICENSE` | MIT License, "Copyright (c) 2023-2026 The ggml authors". It is a tool; it places no terms on converted weights. |
| Spider evaluator (test-suite-sql-eval) | `e97acc546ecbee8fa27fa8dbf025ef61493a876c` | `https://raw.githubusercontent.com/taoyds/test-suite-sql-eval/<commit>/LICENSE` | Apache License 2.0. Used for evaluation only; it does not touch the weights. |

**Decision D3 (owner, 2026-12-08):** the published derivatives (the SFT LoRA adapter and the
GGUF Q4_K_M file) are released under **CC BY-SA 4.0**. Spider is CC BY-SA 4.0, and the licence
text does not settle whether its ShareAlike term reaches weights fine-tuned on it, so the owner
chose the ShareAlike licence. This does not change the base model's licence: Qwen2.5-Coder-1.5B-Instruct
stays Apache-2.0, and its licence file and "Copyright 2024 Alibaba Cloud" notice are shipped
unchanged with the derivatives. Spider is credited in the model card; no Spider data is
included in the model repository.
