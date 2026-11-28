# Third-party notices

This project's own code and documentation are MIT-licensed (see `LICENSE`). The following
third-party material is used but **not** redistributed in this repository, and keeps its own licence.

| Material | Use | Licence | Source |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (Alibaba Cloud / Qwen team) | Base model, downloaded at training time; fine-tuned derivatives will be released under Apache-2.0 with attribution | Apache-2.0 (verified on the model card and LICENSE file, 2026-11-25) | https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct |
| Spider 1.0 (Yu et al., 2018) | Training data and evaluation benchmark, downloaded by script, never committed | CC BY-SA 4.0 (re-verified before download at SQL-2) | https://yale-lily.github.io/spider |

**Redistributed in this repository:** the official Spider evaluator (`evaluation.py`,
`process_sql.py`, `exec_eval.py`, `parse.py`) from https://github.com/taoyds/test-suite-sql-eval at
commit `e97acc546ecbee8fa27fa8dbf025ef61493a876c`, Apache-2.0, copied unmodified with its `LICENSE`
into `src/text2sql/eval/spider_official/` (adapter: `src/text2sql/eval/official.py`).
`data/manifest.json` and `data/stats.json` contain Spider example IDs, database names and
statistics derived from Spider (CC BY-SA 4.0, Yu et al., 2018), shared under the same licence.

The toy bookstore database in `src/text2sql/spike/data/` was written for this project.
