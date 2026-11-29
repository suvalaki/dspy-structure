# Decision-model sampling of a BoolQ program

This independently buildable recipe depends on `dspy-structure`, shared cookbook
support and the BoolQ recipe library. Native Optuna selects root and nested
implementations; a separate native DSPy decision LM supplies rich `Choice`
probability evidence to `DecisionSampler`. Task weights and prompts stay fixed.

Inspect the typed Pydantic Settings CLI without network, dotenv or credentials:

```powershell
uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision
uv run --locked --project cookbook/decision dspy-cookbook-decision --help
```

The recipe owns `DecisionSettings` and the comparison/context policy. BoolQ owns
the dataset contract, conversions, metric and portfolio. Shared support provides
generic sampling, native evaluation, validated LM construction and reports.
Every recipe setup creates a fresh explicit registry. Registrations declare child contracts. Explicit adapters request each selected
child by slot and pass the ordinary module to the implementation constructor.
There is no process-global registry or existing-object replacement.

Task and selector each have configurable model, OpenAI-compatible API base,
credential reference and generation settings. These explicit live commands make
task calls and paid selector calls; they are not executed by offline validation:

```powershell
uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision `
  --run --env-file .env --decision.api-key-env OPENAI_API_KEY `
  --task.base-url http://127.0.0.1:11435/v1 `
  --task.model hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M `
  --decision.base-url https://openrouter.ai/api/v1 `
  --decision.model openai/gpt-4.1-mini `
  --policies random,tpe,decision,decision-no-history `
  --selection-size 8 --test-size 16 --trials 8 --seed 7 `
  --output evidence/cookbook-decision-reproduction
```

Keep `OPENAI_API_KEY` in the explicitly selected ignored `.env`, or enable
process settings with `--use-env`. CLI values override explicit construction
values, enabled process settings, selected dotenv values and defaults, in that
order. Credentials are secret and excluded from public reports; task and selector
credentials remain independent. No implicit dotenv search or environment mutation
occurs. Use absolute project/env-file/output paths from another directory.

The default endpoints retain the historical model IDs, but common execution now
uses native DSPy `lm15` Chat Completions. Generic endpoints need no Ollama
administration or model-digest API. Optional `--verify-pinned-ollama` checks the
historical Qwen GGUF SHA256; `--openrouter-catalog` explicitly snapshots public
rates. See [the setup guide](../../docs/cookbook/index.rst) for optional Docker
Ollama provisioning. A matching weight hash does not reproduce the historical
LiteLLM/Ollama request path; use preserved sources for that exact protocol.

Each policy retains three enqueued reference trials plus five sampled trials
with defaults of 8 selection rows, 16 held-out rows, 8 trials and seed 7. Context
includes the objective/rubric, active eligible IDs, previous same-trial choices,
registered candidate descriptions and two public selection demonstrations.
A small explicit JSON context callback supplies the task briefing; implementation
source and constructor arguments are not disclosed.
The full-context policy adds the latest four completed configurations plus the
best when distinct. The no-history ablation removes prior-trial history only.
Neither selector sees held-out content or scores.

Fresh artifacts default to `evidence/cookbook-decision-runs`; existing artifacts
are rejected unless `--overwrite` is explicit. Native studies are fresh on each
run, and failed checkpoints remain reviewable. Outputs contain trial selections
and probabilities, captured contexts, fixed held-out assessments, settings,
provenance and separate task/selector usage. Optional catalog-based dollar
estimates are not invoices. Errors do not silently fall back to random sampling.

Current execution uses the breaking 0.2.0rc2 adapter construction API and a native
Optuna objective. Historical 0.1 sources and reports remain unchanged. All four historical policies
selected direct answering at 75% held-out accuracy on one seed; direct was
enqueued first. This seven-configuration portfolio and tiny sample do not
establish search-efficiency superiority. The refactor ran no live model calls.
See [the detailed recipe](../../docs/cookbook/decision.rst) for historical evidence
and [configuration](../../docs/cookbook/configuration.rst) for the current API.
