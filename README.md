# Text-to-SQL with verifiable rewards

Fine-tuning a small code model (Qwen2.5-Coder-1.5B-Instruct) for Text-to-SQL on Spider with
QLoRA SFT and then GRPO using an execution-based reward (DPO on execution-ranked pairs if GRPO is
infeasible on a free T4, labelled as such), served as a quantized GGUF model behind a read-only
SQLite executor.

**Status: SQL-1 (design, scaffold, GRPO feasibility spike) done, pending the end-of-milestone
review. Spike decision: GRPO
(G=4, ~3.2 T4-hours projected for 300 steps); checkpoint resume verified on a T4. No model
results yet: SFT and evaluation start at SQL-2.** Evidence: [`results/spike/`](results/spike/).

Design: [`docs/design/SQL-1_design.md`](docs/design/SQL-1_design.md).

## Quick start (local, CPU)

```bash
python -m uv sync --locked
python -m uv run pytest
```

Training runs in Google Colab: see [`notebooks/`](notebooks/).

The full README (19-point template), results and model card come at SQL-6.
