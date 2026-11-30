# AG News sampler trials-to-target experiment

Inspect the fixed comparison plan without clients, secrets, MLflow initialization
or data loading:

```sh
uv run --locked --project cookbook/sampler_comparison python -m dspy_structure_cookbook_sampler_comparison
```

Random, grouped/multivariate TPE and DecisionSampler search the same 39 prewritten
AG News configurations. Paired sampler seeds, randomized policy order, fresh
studies and equivalent uncached initialization keep the comparison explicit.
Accuracy is the objective. **Trials-to-target** counts every attempted native
trial through the first completed trial reaching the predeclared target; failed
and pruned attempts consume the budget. Nonhits retain a null count.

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

Small typed runner callbacks expose run, trial and assessment stages. The MLflow
callback records objective scores, selected parameters, winner/heldout results
and trials-to-target. Normal setup lives in the runner, with native DSPy
autologging for traces. Exact native choice paths are retained in a JSON-valued
`choices` parameter and `trial.json` artifact, because MLflow parameter keys
reject some characters in Optuna's paths. There is no tracking framework,
Optuna autolog function, or deprecated integration callback. The
[full guide](../../docs/cookbook/sampler_comparison.rst) describes the callback
stages and artifact layout.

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

After freezing the models, data and target, select the optional Python client
extra and point the runner at that server:

```sh
uv run --locked --project cookbook/sampler_comparison --extra mlflow python -m dspy_structure_cookbook_sampler_comparison --run --target-percent 85 --task.model YOUR_TASK_MODEL --task.base-url http://localhost:11434/v1 --decision.model YOUR_DECISION_MODEL --decision.base-url http://localhost:11434 --mlflow.enabled --mlflow.tracking-uri http://127.0.0.1:5000 --output evidence/my-tracked-comparison
```

These are opt-in execution commands, not offline tests. The Compose service and
Python extra are separate options; disabled logging needs neither. Omitting the
tracking URI still uses the runner's local SQLite store without a server.

Default inspection is offline. The target is unset and sample sizes are
provisional. Use an independent pilot to choose a meaningful target and sizes,
then freeze the conditions before comparing samplers. A budget at or below TPE's
startup count tests execution, not adaptive search. The existing local smoke
receipt verifies only execution on three authored snippets; it establishes no
AG News accuracy or search-efficiency advantage. Tests and documentation make no
live model calls.

Earlier artifacts under `evidence/sampler-comparison` and
`evidence/live-local-smoke` remain historical timing-based reports. Their values
and original sources are not rewritten or automatically migrated. The original
basic AG News recipe and historical BoolQ reports also remain separate.
