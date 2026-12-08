# KV Cache — Measurement Deferred

> **Superseded (2026-12-08):** the measurement has since been run on a Colab CPU runtime; see
> [`KV_CACHE.md`](KV_CACHE.md). This file is kept unchanged below as the record of the deferral.

**Status: Explained, not measured.**

## Planned experiment

The planned comparison uses the same 40 difficulty-stratified test questions with the SFT model in Hugging Face Transformers (FP32, CPU), once with KV caching enabled and once with caching disabled.

The experiment is designed to record latency, time to first token, decoding speed, memory information and whether greedy outputs are identical across the two modes.

**This experiment was not run.**

## Reason for deferral

The experiment's safety gate requires at least 9 GiB of free RAM. The available laptop memory did not meet this requirement under the conditions available.

The measurement is possible in principle on a machine with sufficient free memory. It remains outstanding.

## Expected effect of KV caching

During autoregressive decoding, attention needs the keys and values associated with earlier tokens.

With KV caching enabled, previously computed keys and values are retained and reused during subsequent decoding steps. Without caching, the model recomputes the keys and values for the preceding sequence at each step.

Caching reduces redundant computation during generation. It changes the computational cost, not the intended model output. With deterministic greedy decoding and otherwise identical conditions, outputs are expected to be identical; this expectation has not been experimentally verified in this project.

## Calculated cache-size estimate — not measured

For the model configuration:

- Layers: 28
- Key/value heads: 2
- Head dimension: 128
- FP32: 4 bytes per value

The estimated cache requirement per token is:

`2 × 28 × 2 × 128 × 4 = 57,344 bytes/token`

At FP16, the corresponding estimate is 28,672 bytes/token.

Using the median sequence length of 274 tokens from the SFT F16 benchmark, the FP32 estimate is approximately 15 MiB.

At a context length of 4,352 tokens, the FP32 estimate is approximately 238 MiB.

These are configuration-based arithmetic estimates, not measured memory consumption. Actual memory use depends on runtime implementation and allocation behaviour.

## Relationship to the GGUF results

The six GGUF variants in the main SQL-5 benchmark were measured independently using llama.cpp, with its KV cache enabled by default.

Those six benchmark results remain complete and valid on their own.

The deferred KV experiment uses a different inference engine and FP32 precision. Any future KV-cache measurements must be interpreted within that experiment and must not be directly compared with the GGUF benchmark table.

**Traceability:** P1-R21 is explained, but its latency-with-and-without-cache measurement remains outstanding.
