# AG News sampler comparison experiment

Inspect the fixed comparison plan without clients, secrets, MLflow initialization
or data loading:

```sh
uv run --locked --project cookbook/sampler_comparison python -m dspy_structure_cookbook_sampler_comparison
```

Random, grouped/multivariate TPE and DecisionSampler search the same 39 prewritten
AG News configurations. Paired sampler seeds, randomized policy order, fresh
studies, equivalent initialization and common task/cache settings keep the
comparison explicit.
Accuracy is the objective. The default budget is **39 native trial attempts per
sampler/seed**. Repeated configurations and failed/pruned trials consume that
budget; it does not guarantee visiting all 39 distinct configurations.

The accuracy target is optional. Omit it to run the full trial budget, subject
to the configured failure policy. Set `--target-percent` to stop at the first
completed trial reaching a predeclared accuracy. **Trials-to-target** then counts
every attempt through that hit. Targetless runs leave target metrics null;
targeted nonhits keep a null trials-to-target count.

Each run reports trial scores/configurations, the best score by trial, the winning
configuration and its separate heldout score. The actual evaluated winner is
assessed after search. The old custom clocks, deadline rules, latency/usage
counters and timing report fields were deleted. Native traces provide durations.
Endpoint request timeouts remain normal client configuration.

Task inference uses `LMSettings` and OpenAI-compatible chat. The separate selector
uses `DecisionLMSettings` and native System One probabilities. `DecisionSampler`
rejects ordinary chat clients; generated confidence numbers are not accepted.
Decision settings expose no generation temperature, token limit or seed. Both
models have explicit independent IDs, endpoints, credentials, retries and caches.
A local task chat base can be `http://localhost:11434/v1`; the decision base is
the origin `http://localhost:11434`, with `/v1/systemone` appended by the transport.
Both IDs must name local weights for local inference; localhost can route cloud
models too.

Native DSPy caching passes through the existing model settings. Task caching
defaults to `True`; decision caching defaults to `False`. The CLI exposes
`--task.cache` / `--no-task.cache` and `--decision.cache` /
`--no-decision.cache`. Plans record the selected booleans, and the runner does
not replace or reset the global native cache between studies.

A repeated trial still constructs and runs its program through `dspy.Evaluate`
and the metric. When tracing is enabled, article-root traces and reference-answer
annotations still run. A matching LM request can reuse its native cached
response, including an evidence step shared by different configurations. There
is no whole-score, module-output or subtree cache. Keep `task.seed` common across
samplers; `--seeds` changes sampler proposals rather than task generation.

The cookbook's [study.py](src/dspy_structure_cookbook_sampler_comparison/study.py)
makes cache setup visible in `main`, before `execute`: it calls native
`dspy.configure_cache(enable_memory_cache=True, enable_disk_cache=True,
disk_cache_dir=str(options.cache_dir))`. Generic `execute` and the core do not configure
the cache. The script's directory selects the native namespace; the JSON model
booleans separately control which clients use it.

Use a fresh campaign-specific directory for fixed endpoint/model/weight
identities: native cache keys omit API base addresses and do not fingerprint
model weights. That same namespace remains shared across all nine studies in
the three-sampler, three-seed example below.

Small typed runner callbacks expose run, trial and assessment stages. The MLflow
callback records objective scores, selected parameters, winner/heldout results
and optional target metrics. MLflow records are flat: each trial, heldout
assessment and optimization summary has sampler, seed and order parameters;
trials also have their native trial number. There is no parent-run hierarchy.
Normal setup lives in the runner, with native DSPy
autologging for traces. Exact native choice paths are retained in a JSON-valued
`choices` parameter and `trial.json` artifact, because MLflow parameter keys
reject some characters in Optuna's paths. There is no tracking framework,
Optuna autolog function, or deprecated integration callback. The
[full guide](../../docs/cookbook/sampler_comparison.rst) describes the callback
stages and artifact layout.

When tracing is enabled, an evaluation callback also attaches each article's
dataset category as a native MLflow `expected_answer` expectation on the article
root trace. This is the reference label, not generated reasoning. Gold labels
stay outside task/decision prompts; intermediate evidence and selector traces
receive no reference. The callback adds annotations, not spans, and is removed
with the runner's tracing setup. Existing traces can be backfilled from verified
dataset rows without rerunning inference. Annotation failures follow DSPy's
native callback-warning behavior.

To enable MLflow on an explicitly configured run, select the package's `mlflow`
extra and add `--mlflow.enabled`. `--mlflow.tracking-uri` selects an existing
HTTP(S) or SQLite store; omitting it creates `mlflow.db` and artifacts under the
reserved output directory. The URI must not embed credentials.
`--mlflow.experiment-name` and `--mlflow.log-traces` configure the experiment and
native trace capture. Inspection still only prints the plan.

For an optional local tracking UI, the package includes an opt-in Compose
profile. From the repository root, start it explicitly:

```sh
docker compose -f cookbook/sampler_comparison/compose.yaml --profile mlflow up -d mlflow
```

The service builds a local UI image on the pinned
[official MLflow 3.18.0 image](https://mlflow.org/docs/latest/docker/).
Its [Dockerfile](mlflow_ui/Dockerfile) applies only the upstream
[DSPy 3.5 chat-rendering fix](https://github.com/mlflow/mlflow/pull/27909) to the
release's frontend. The backend, Python client and native DSPy autologging stay
unchanged. First startup downloads the pinned frontend build dependencies and
runs the upstream rendering tests; later builds reuse Docker's cache.

Existing DSPy task traces render as chat after refreshing the UI. Raw trace
records are preserved; native decision distributions keep their structured
representation. No extra tracing callback, span processor or logging layer is
added.

It exposes the UI only at `http://127.0.0.1:5000` and keeps SQLite metadata and
artifacts in the named `mlflow-data` volume. Stopping the service preserves that
volume. It neither starts nor changes model services.

For a full study, save explicit `ComparisonSettings` JSON, for example
`build/my-study/settings.json`:

```json
{
  "task": {
    "model": "qwen2.5:3b",
    "base_url": "http://127.0.0.1:11434/v1",
    "cache": true,
    "seed": 7
  },
  "decision": {
    "model": "tev1:0.8b",
    "base_url": "http://127.0.0.1:11434",
    "cache": false
  },
  "trials": 39,
  "seeds": [7, 17, 27],
  "selection_size": 200,
  "test_size": 400,
  "target_percent": null,
  "mlflow": {
    "enabled": true,
    "tracking_uri": "http://127.0.0.1:5000"
  },
  "output": "evidence/my-larger-comparison"
}
```

Inspect it through the cookbook script before execution. Inspection reads only
the explicitly selected JSON and prints the plan; it does not configure the
global cache, load rows or create clients:

```sh
uv run --locked --project cookbook/sampler_comparison --extra mlflow python -m dspy_structure_cookbook_sampler_comparison.study --settings-file build/my-study/settings.json --cache-dir build/my-study/dspy-cache
```

Add the script's `--run` to explicitly execute the campaign:

```sh
uv run --locked --project cookbook/sampler_comparison --extra mlflow python -m dspy_structure_cookbook_sampler_comparison.study --settings-file build/my-study/settings.json --cache-dir build/my-study/dspy-cache --run
```

When MLflow tracing is enabled, this script visibly sets the native
`MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false` before the first trace. Synchronous
export lets native DSPy autologging attach each article's score after the trace
is saved, including fast cache hits. No additional metric callback is needed.
Launch the script in a fresh Python process: MLflow reads this setting when it
creates its exporter. Python callers configuring their own runner should set
the same native environment variable before creating any traces. Inspection
and runs without MLflow tracing leave this setting alone. Trial aggregate
scores are calculated independently of trace assessment logging.

`--run` is required on this script even if the JSON contains `"run": true`.
These are opt-in execution commands, not offline tests. The Compose service and
Python extra are separate options; disabled logging needs neither. Omitting the
tracking URI still uses the runner's local SQLite store without a server.

This requests 39 attempts for each of three samplers and three seeds, or 351
total if all runs finish their budgets. Repeats count. An optional predeclared
`target_percent` in JSON enables early stopping; without it, compare
best-score-by-trial and separate heldout quality.

The script defaults to the task's native `load_splits` loader. Row counts alone
do not identify the frozen balanced cohort. A caller with validated frozen rows
can use `study.main(cli_args=[...], data_loader=load_frozen_rows)` with an
application-owned loader, while retaining the script's visible cache setup.
The authorized local larger-data study uses 200 selection / 400 heldout rows
from that frozen cohort after offline checks and review. Its 100 calibration
rows remain reserved and unused; no additional evaluation is hidden here.

Default inspection is offline. Sample sizes are provisional. Use an independent
pilot to choose meaningful sizes and, when wanted, a target; freeze the
conditions before comparing samplers. A budget at or below TPE's
startup count tests execution, not adaptive search. The existing local smoke
receipt verifies only execution on three authored snippets; it establishes no
AG News accuracy or search-efficiency advantage. Tests and documentation make no
live model calls.

Previous 55% target runs retain that target and their original MLflow grouping.
Earlier reports under `evidence/sampler-comparison` and
`evidence/live-local-smoke` retain their original timing protocol. Their values
and original uncached settings/sources are not rewritten or automatically
migrated. The original
basic AG News recipe and historical BoolQ reports also remain separate.
