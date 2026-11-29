# Decision-model sampling with a fixed Hugging Face model

This installable recipe depends on `dspy-structure`, the shared cookbook library
and the BoolQ recipe library. Optuna selects a DSPy program's root and nested
implementations. Qwen's model weights stay fixed; an independent OpenRouter
decision model supplies native DSPy `Choice` probabilities to `DecisionSampler`.

From the repository root, inspect the recipe without network calls or credentials:

```powershell
uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision
```

Prepare the exact local Hugging Face GGUF model in the cookbook Ollama service:

```powershell
docker start dspy-cookbook-ollama

docker exec dspy-cookbook-ollama ollama pull hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M
```

See `docs/cookbook/index.rst` for creating that GPU service if it does not exist.
The runner checks the installed model blob against the pinned Hugging Face file
SHA256 before inference, rather than relying on a mutable model tag.

Place your OpenRouter key in `OPENAI_API_KEY` in an ignored `.env`, then explicitly
opt into real local task calls and paid selector calls:

```powershell
uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision `
  --run --env-file .env `
  --base-url http://127.0.0.1:11435 `
  --decision-model openai/gpt-4.1-mini `
  --policies random tpe decision decision-no-history `
  --selection-size 8 --test-size 16 --trials 8 --seed 7 `
  --output evidence/cookbook-decision-reproduction
```

The key is read only for decision policies, passed directly to the fixed OpenRouter
endpoint and never given to the local task LM. There is no import-time dotenv
loading, environment mutation or credential CLI argument. Use absolute `--project`,
`--env-file` and `--output` paths when launching from another directory.

Each policy uses three enqueued reference trials plus five sampled trials.
Context-enabled decisions receive the objective and rubric, exact eligible IDs,
current structure and previous choices, candidate descriptions, bounded source,
two bounded public selection demonstrations and the latest four completed
configurations plus the best when distinct. The no-history ablation removes only
the prior-trial history. Neither selector receives held-out examples or scores.

Outputs include raw trial probabilities and selections, captured context JSON,
held-out reference/selected results, model fingerprints, task and selector usage,
and `comparison.csv`. Estimated selector dollars use observed tokens and a
snapshot of public rates; they are not an invoice. Failed studies retain their
context and observed selector usage and propagate errors instead of falling back
to random sampling. The guide at `docs/cookbook/decision.rst` explains the setup,
APIs, measured results and limits.
