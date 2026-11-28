# SQL-2 free API providers: verification, selection and hard limits

Verification date: **2026-11-26**. Sources are official provider documentation only (no blog posts
or third-party quota claims). **Spending limit: zero** - no paid APIs, paid credits, trials that
need a payment method, or endpoints that can fall back to billing.

These are **external reference baselines** for evaluation only. Per the workspace rules the
application LLM stays Gemini; no API output is ever used as training data for this project's
models (Gemini and Groq terms both forbid using the services to build competing products).

## 1. Providers investigated

| Provider | Free API without payment method? | Decision | Evidence (official) |
|---|---|---|---|
| Google Gemini API | Yes ("unpaid quota in Gemini API"; billing only to move to a paid tier) | **Selected**: `gemini-3.5-flash-lite` (owner decision C) | [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [pricing](https://ai.google.dev/gemini-api/docs/pricing), [model](https://ai.google.dev/gemini-api/docs/models), [terms](https://ai.google.dev/gemini-api/terms) (redirect to aistudio.google.com/docs/...) |
| Groq | Yes: "To upgrade from the Free tier to the Developer tier, you'll need to provide a valid payment method" | **Selected**: `qwen/qwen3.8-27b` (instruct mode); free-plan limits verified in the owner's console 2026-11-27 | [deprecations](https://console.groq.com/docs/deprecations), [models](https://console.groq.com/docs/models), [Qwen 3.8 27B](https://console.groq.com/docs/model/qwen/qwen3.8-27b), [gpt-oss-120b](https://console.groq.com/docs/model/openai/gpt-oss-120b), [rate limits](https://console.groq.com/docs/rate-limits), [reasoning](https://console.groq.com/docs/reasoning), [billing FAQ](https://console.groq.com/docs/billing-faqs), [your data](https://console.groq.com/docs/your-data), [services agreement](https://console.groq.com/docs/legal/services-agreement), [OpenAI compatibility](https://console.groq.com/docs/openai) |
| Cerebras | No: "Add a valid payment method to receive a one-time $5 promotional credit", credits expire after 30 days | Rejected (payment method, trial only) | [pricing](https://www.cerebras.ai/pricing), [rate limits](https://inference-docs.cerebras.ai/support/rate-limits) |
| Mistral La Plateforme | No: "Creating API keys and using the API require billing activation and pay-as-you-go" | Rejected (billing activation) | [usage and limits](https://docs.mistral.ai/deployment/laplateforme/tier/) |
| GitHub Models | Retired: "As of July 30, 2026, GitHub Models has been fully retired" | Rejected (no longer exists) | [docs](https://docs.github.com/en/github-models/use-github-models/prototyping-with-ai-models) |
| OpenRouter `:free` models | Yes, but 50 requests/day without purchased credits; free-route training depends on the upstream provider and is not stated per model | Rejected (training/retention not verifiable per model; tight cap) | [limits](https://openrouter.ai/docs/api-reference/limits), [privacy](https://openrouter.ai/docs/features/privacy-and-logging) |
| Gemma via the Gemini API | Pricing page mentions "Gemma 4" as free, without a model ID; the Gemma API doc page returns 404 | Rejected (model ID not verifiable) | [pricing](https://ai.google.dev/gemini-api/docs/pricing) |

## 2. Selected models

### Gemini `gemini-3.5-flash-lite` (Google AI Studio free tier)

- **Model:** `gemini-3.5-flash-lite`, stable; input token limit 1,048,576, output token limit
  65,536 (model page). Pricing page, free tier: input and output "Free of charge".
- **Verified limits (owner's AI Studio rate-limit page, 2026-11-26):** 15 RPM, 250,000 TPM,
  20 RPD. The docs state limits are per project and "Requests per day (RPD) quotas reset at
  midnight Pacific time"; per-model free numbers are shown only in AI Studio.
- **Data terms (Unpaid Services):** Google "uses the content you submit ... to provide, improve,
  and develop Google products"; "human reviewers may read, annotate, and process your API input
  and output"; "Do not submit sensitive, confidential, or personal information". Spider is a
  public CC BY-SA benchmark with no personal data, so sending its questions and schemas is
  acceptable. Restriction: "You may not use the Services to develop models that compete with the
  Services" - Gemini outputs are used for evaluation only, never for training.
- **Why test it:** the design's external reference point (P1-R13); strong general model.
- **Comparison limits:** proprietary, so no revision pinning; `temperature=0` plus `seed`, but
  provider-side determinism is not guaranteed; 200-question subset only (quota).

### Gemini `gemini-3.1-flash-lite` (second Gemini model, owner-delegated choice, 2026-11-27)

The owner asked for one more free model of similar strength, chosen and limited by me from the
docs. Each free Gemini model has its own quota, so it runs alongside 3.5 Flash-Lite every day as a
**separate baseline** (never as a fallback inside another model's run: mixed outputs would make a
model's score meaningless).

- **Why this model:** the previous stable Flash-Lite generation, i.e. the same tier as the
  reference. Model page: "Stable: `gemini-3.1-flash-lite`", input 1,048,576 / output 65,536 tokens,
  "Latest update: May 2026"; pricing page free tier: input and output "Free of charge"; deprecations
  page: shutdown **2027-05-07** (after this run).
- **Rejected:** `gemini-2.5-flash` - deprecated, shutdown **2026-12-01**, after which requests are
  routed to 3.5 Flash-Lite (results would silently change model); `gemini-2.5-flash-lite` - older,
  weaker generation; `gemini-3.6-flash` / `gemini-3.8-flash` - stronger Flash tier, not similar
  strength.
- **Limits - an explicit assumption:** Google publishes no per-model free-tier numbers ("View your
  active rate limits in AI Studio"). On the owner's instruction the config uses the owner-verified
  3.5 Flash-Lite limits (15 RPM, 250k TPM, 20 RPD) with `basis: assumed`, and the same application
  limits (20/day, 12 RPM, 200k TPM). This cannot cost anything: the project has no billing account,
  so the API answers requests above the free quota with 429; the client stops on the daily-quota
  429 and records Google's actual limit from the error details (`quotaValue`).

### Gemini pool - mixed-model run (owner decision 2026-11-28)

To finish the 200 questions as fast as the free quotas allow, the owner chose a **pool**: each
question goes to the first model with quota left today (order: `gemini-3.5-flash-lite`,
`gemini-3.1-flash-lite`, `gemini-2.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.8-flash` - the
current free Gemini text models on the pricing/model/deprecations pages; `gemini-2.5-flash` is
excluded because it is rerouted on 2026-12-01). When a model's budget is used or Google reports
its daily quota exhausted, the next model answers.

- **Reported as a MIXED-MODEL result:** the answering model is stored on every prediction and
  item, the comparison report prints the per-model counts and labels the run as a pool. It is
  never presented as a single model's score.
- **Limits:** 3.5 Flash-Lite keeps the owner-verified 20/day. The other four publish no free-tier
  numbers, so their limits are `basis: provider_enforced`: the application caps each at 200/day
  (hard ceiling 250) and Google's own daily-quota 429 is the real stop; the limit it reports
  (`quotaValue`) is recorded, and that model's ledger is blocked until the Pacific-day reset.
  No billing account, so over-quota requests are rejected, never charged.
- **Shared quota:** per-model ledgers are shared with the single-model runs (sections 5/5b), so
  the pool and those runs can never double-spend one model's quota.

### Groq `qwen/qwen3.8-27b`, instruct mode (Groq free plan)

**Correction (2026-11-26).** The first version of this document selected
`llama-3.3-70b-versatile` from the models page, where it is still listed (now as an
Enterprise row). Groq's deprecations page says it was shut down on **2026-08-16** for free and
developer usage ("This deprecation applies to free and developer-tier usage"). The owner caught
this; the deprecations page is now part of the check, and the config rejects every model listed
there (`GROQ_DEPRECATED_MODELS`).

**Candidates (current, not deprecated):**

| | `openai/gpt-oss-120b` | `qwen/qwen3.8-27b` |
|---|---|---|
| Status | Production | Preview ("intended for evaluation purposes only" - this is evaluation) |
| Context / max output | 131,072 / 65,536 | 131,072 / 16,384 |
| Reasoning | Always reasons; `reasoning_effort` only `low`/`medium`/`high` (no off switch) | `reasoning_effort: none` - "Disable reasoning. The model will not use any reasoning tokens." |
| Fits the shared 256-token output limit | Not determinable: the docs do not say whether hidden reasoning counts toward `max_completion_tokens` | Yes, in instruct mode |
| Deprecation history | Groq's recommended replacement for the shut-down models | `qwen/qwen3.6-27b` was replaced by it (shutdown 2026-09-14) |

**Selected: `qwen/qwen3.8-27b` with `reasoning_effort: none`, `reasoning_format: hidden`.** It is
the only current Groq chat model that can run under the same conditions as the other baselines:
no reasoning tokens, the same 256-token output limit, temperature 0, the same prompt and
demonstrations. It also gives an in-family comparison (Qwen2.5-Coder 1.5B locally vs Qwen 3.8
27B). gpt-oss-120b would need a much larger output budget for its reasoning, a documented
deviation that would weaken the controlled comparison; it remains a possible later extension.
Risk: a preview model can be deprecated; requests would then fail, the run stops (fatal error)
and partial results are reported as such.

- **Free-plan limits: NOT published in the docs.** The rate-limit page shows one table, which it
  calls "the base limits for the Developer plan" (gpt-oss-120b and qwen3.8-27b: 30 RPM, 1K RPD,
  8K TPM, 200K TPD), and the models page shows different Developer figures (250K TPM, 1K RPM) for
  the same IDs. Neither applies to the free plan by assumption. Daily reset behaviour is not
  documented. => The free-plan limits were taken from the owner's console
  (https://console.groq.com/settings/limits) on **2026-11-27**: `qwen/qwen3.8-27b` **30 RPM,
  1,000 RPD, 8,000 TPM, 200,000 TPD** (the same numbers as the docs' table). Before that the
  baseline was locked (`verified: null`).
- **Live check at run time:** Groq documents that `x-ratelimit-limit-requests` / `-remaining-requests`
  "Always refers to Requests Per Day (RPD)" and `x-ratelimit-*-tokens` to Tokens Per Minute. The
  client records them on every response and stops if the configured daily budget or TPM exceeds
  the live limits; zero remaining daily requests blocks the ledger. One approved
  `preflight --call` reports these live limits.
- **Billing:** free tier needs no payment method; automatic billing applies only after an upgrade.
  Keep the organisation on the Free plan with no payment method.
- **Data terms:** "Groq is not permitted to use Inputs or Outputs for training or fine-tuning any
  AI Model Services or other models"; "By default, Groq does not retain customer data for
  inference requests". Customers may not use the services to build competing products -
  evaluation only. No benchmarking restriction found.
- **Decoding:** temperature 0 is converted to 1e-8; `seed` is best effort ("Determinism is not
  guaranteed"); `n` must be 1. Reasoning tokens (if any) are recorded per call.
- **Key:** Colab Secret / env `GROQ_API_KEY`.

## 3. Hard application limits (enforced in code, below the verified limits)

Validation (`text2sql.config._ApiEngine`): `max_rpm` strictly below the verified RPM; daily
requests at most the verified RPD; `max_tpm` and the daily token budget at most 80% of the
verified TPM/TPD. A missing `verified` block makes every run and `preflight --call` refuse.

| | Gemini | Groq |
|---|---|---|
| Verified | 15 RPM, 250k TPM, 20 RPD | 30 RPM, 8k TPM, 1,000 RPD, 200k TPD (owner's console, 2026-11-27) |
| Daily requests | **20** (owner-approved maximum; retries count) | **300** (30% of RPD) |
| Requests/minute | **12** | **10** |
| Tokens/minute | **200,000** (80%) | **6,000** (75%) |
| Daily tokens | - (no TPD) | **150,000** (75%) |
| Max output tokens | 256 | 256 |
| Daily window | Pacific calendar day (documented reset) | rolling 24 h (reset undocumented; never less safe) |
| Retries | 4, exponential backoff + jitter, server `retryDelay` honoured | 4, backoff + jitter, `retry-after` honoured |
| Live limit check | - | stop if config exceeds `x-ratelimit-limit-*` headers |
| Gemini 3.1 Flash-Lite | assumed 15 RPM / 250k TPM / 20 RPD (`basis: assumed`) | app: 20/day, 12 RPM, 200k TPM; separate ledger; Google's real limit is recorded from 429 `quotaValue` |
| Gemini pool | 3.5 FL owner-verified; others `provider_enforced` (unpublished) | 3.5 FL 20/day; others <= 200/day each (ceiling 250), 12 RPM; stop on Google's daily 429 |

Behaviour (`text2sql.generate.api_base.quota_aware_call`, `quota.QuotaLedger`):

- The persistent ledger lives on Drive (`MyDrive/text2sql/sql2/quota_<provider>_<model>.json`),
  one per provider and model, shared by every run and the preflight; every attempt is recorded
  **before** it is sent, then corrected to the provider-reported token count.
- A daily budget would be exceeded -> the run stops cleanly (`QuotaExhausted`) and resumes later;
  completed questions are never regenerated.
- Provider says the *daily* quota is used -> the ledger blocks until the window resets.
- 429 per-minute, 5xx, network errors -> backoff and retry (each retry counted).
- Billing signals -> stop immediately (`BillingRisk`): HTTP 402, or billing/payment wording in a
  non-429 error. (429 responses are classified first: Gemini's quota message says "check your
  plan and billing details" and Groq's links to `/settings/billing`; those are rate limits.)
- 400/401/403/404 -> stop immediately (configuration error; would repeat for every question).
- API keys only from Colab Secrets / env (`T2S_GEMINI_API_KEY`, `GROQ_API_KEY`), never
  printed, logged or written; scrubbed from error text.

## 4. Experimental protocol for the API baselines

- Same seeded, difficulty-stratified **200-question subset** of Spider dev for every API model
  (`subset_seed: 1234`; easy 48, medium 86, hard 34, extra 32; all 20 dev databases; ID-list
  SHA-256 prefix `7565f0dcbd736bdd`). Qwen baselines run on all 1,034 questions and are also
  reported on the same 200 IDs for paired comparisons.
- Same schemas, prompt template and the same three fixed train demonstrations (identical messages
  across providers, `prompt_version` recorded in `meta.json`).
- Scoring: the common harness. Primary numbers use the official evaluator setting
  (`value_placeholder` on); `--no-value-placeholder` is reserved for SQL-3 validation/checkpoint
  selection and SQL-4 rewards. Every metrics file records its setting.
- Known non-parity: provider-side determinism is not guaranteed for either API; Gemini may use
  "thinking" tokens (recorded per call, with finish reasons; truncation is flagged).
