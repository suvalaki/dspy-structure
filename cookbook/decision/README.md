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

Task inference uses `LMSettings` and OpenAI-compatible chat. The separate selector
uses `DecisionLMSettings` and native System One requests. `DecisionSampler`
requires native decision capability and rejects ordinary chat clients; it never
asks a chat model to generate confidence numbers or maps token logprobs to choices.
Both clients have independent model IDs, endpoints, credential references,
timeouts, retries and caches. Only task settings expose generation temperature,
token limits and seed.

The following is opt-in future execution, not an offline validation command.
Replace the placeholders with installed task and native decision models:

```powershell
uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision `
  --run --task.model YOUR_TASK_MODEL --decision.model YOUR_DECISION_MODEL `
  --task.base-url http://127.0.0.1:11434/v1 `
  --decision.base-url http://127.0.0.1:11434 `
  --policies random,tpe,decision,decision-no-history `
  --selection-size 8 --test-size 16 --trials 8 --seed 7 `
  --output evidence/cookbook-decision-new-run
```

The decision base is the service origin without `/v1`; DSPy's native transport
appends `/v1/systemone`. The task chat base includes `/v1`. Both models can run
locally without cloud inference charges when their IDs resolve to local weights.
A localhost service can also route cloud models, so its address alone does not
establish local execution. No live service was contacted to verify this example.

Local models need no real API key. For an authenticated service, select an
ignored dotenv file explicitly with `--env-file` and name the credential variable
with `--decision.api-key-env`, or enable process settings with `--use-env`.
CLI values override explicit construction
values, enabled process settings, selected dotenv values and defaults, in that
order. Credentials are secret and excluded from public reports; task and selector
credentials remain independent. No implicit dotenv search or environment mutation
occurs. Use absolute project/env-file/output paths from another directory.

Constructing either client makes no model-catalog or pricing request. Optional
`--verify-pinned-ollama` explicitly checks the historical task model's Qwen GGUF
SHA256; it is independent of native decision-client construction. The archived
OpenRouter catalog option is removed from the current CLI. A matching task weight
hash does not reproduce the historical LiteLLM/Ollama request path; use preserved
sources for that exact protocol.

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
provenance and separate task/selector usage. Unknown cost evidence remains unknown;
no catalog price estimate is treated as measured expenditure. Errors do not
silently fall back to random sampling.

Current execution uses the 0.2.0rc3 adapter construction API and a native Optuna
objective. Historical 0.1 sources and reports remain unchanged. The historical
OpenRouter selector wrote probability numbers as chat output; those measurements
are not evidence for native decision-model performance and are not reproducible
through the current native-only sampler. All four historical policies
selected direct answering at 75% held-out accuracy on one seed; direct was
enqueued first. This seven-configuration portfolio and tiny sample do not
establish search-efficiency superiority. The refactor ran no live model calls.
See [the detailed recipe](../../docs/cookbook/decision.rst) for historical evidence
and [configuration](../../docs/cookbook/configuration.rst) for the current API.
