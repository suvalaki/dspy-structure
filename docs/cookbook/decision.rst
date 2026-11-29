Use a decision model as Optuna's sampler
========================================

This recipe selects a BoolQ program's structure with an independently configured
task LM and decision LM. It does not train weights or optimize generation
settings. A native ``DecisionSampler`` receives probability evidence from the
decision model; Optuna owns study, categorical suggestions, trials, scores and
winner selection. The historical demonstration used a fixed Hugging Face task
model served by Ollama and an OpenRouter selector. Current settings support
independent OpenAI-compatible endpoints without requiring either provider's
administration API.

The installable project is ``cookbook/decision/pyproject.toml``. It depends on
``dspy-structure``, the shared cookbook library and the independent BoolQ recipe
library. The original five recipes also have their own project manifests and
installed modules. A shared uv workspace lock keeps their versions consistent;
there is no source-directory insertion into ``sys.path`` in their entry points.

Two models with separate jobs
-----------------------------

The historical task model is `Qwen's official Qwen2.5-3B-Instruct GGUF
<https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe>`_,
using Q4_K_M quantization through local Docker Ollama. The explicit
``--verify-pinned-ollama`` option verifies the GGUF SHA256 against that pinned
revision and records Ollama identity; it requires that exact historical task
tag. Ordinary endpoint execution needs no model-digest API. This setup uses
Hugging Face's documented `Ollama integration <https://huggingface.co/docs/hub/en/ollama>`_.

The independently configured decision model defaults to ``openai/gpt-4.1-mini`` through OpenRouter's
`OpenAI-compatible API <https://openrouter.ai/docs/quickstart>`_. DSPy's native
LM15 transport and JSONAdapter request rich ``Choice`` output using the provider's
`structured-output support <https://openrouter.ai/docs/guides/features/structured-outputs>`_.
These are elicited probabilities, not calibrated confidence or token logprobs.
The sampler validates and normalizes them, then performs its usual weighted draw;
it does not simply choose the largest probability.

Recipe-owned Pydantic ``DecisionSettings`` contains separate ``task`` and
``decision`` LM settings: model ID, API base, secret/credential-variable reference,
generation bounds, timeout, retries and cache policy. Use ``--env-file PATH``
and/or ``--use-env`` to enable those sources explicitly for ``--run``; the selector
can reference ``OPENAI_API_KEY`` with ``--decision.api-key-env OPENAI_API_KEY``.
Neither LM inherits the other's credentials. Imports, help and default inspection
load no dotenv, call no providers and mutate no environment variables. Secrets
are excluded from public settings and reports. See :doc:`configuration` for
precedence and validated options.

What can change
---------------

The portfolio is the same real hierarchy described in :doc:`boolq`:

.. code-block:: text

   BooleanAnswer
   ├── direct: passage + question -> yes/no
   ├── decomposed: ExtractThenAnswer
   │   ├── evidence: supporting-quotes | counter-evidence
   │   └── answerer: passage + question + notes -> yes/no
   └── reviewed: CompareEvidence
       ├── support: supporting-quotes | counter-evidence
       ├── counter: supporting-quotes | counter-evidence
       └── judge: passage + question + both notes -> yes/no

The root introduces its own active child choices. Support and counter are
independent occurrences with the same nominal signature. Each may choose either
implementation. Their internal native predictors are fixed leaves; the compiled
program performs ordinary DSPy inference without a selector or study.

Context that makes the decision meaningful
--------------------------------------------

The full-context policy uses an ordered middleware pipeline:

1. Native ``OptunaHistoryMiddleware(max_trials=4)`` reads completed configurations
   and adds the best completed trial when it is outside the recent window.
2. ``CompactHistoryMiddleware`` retains configuration IDs, objective and observed
   quality/call/failure summaries, omitting raw per-row predictions from history.
   It transforms existing evidence and computes no extra scores.
3. ``ProgramDescriptionMiddleware`` describes eligible implementations without
   constructing them. ``SourceCodeMiddleware(max_chars=1600)`` adds bounded
   source for these public cookbook classes, with truncation/unavailability flags.
4. ``TaskContextMiddleware`` adds the BoolQ rubric, allowed labels, maximization
   formula and units, fixed task-model identity, pinned selection partition,
   candidate mechanics/call estimates and up to two bounded selection examples.
5. ``CaptureContext`` records the exact final JSON for inspection. It changes
   neither eligible candidates nor the mandatory context contract.

The mandatory context already includes signature instructions/fields, eligible
IDs, current module path, visible partial structure and earlier selections in
the current trial. Candidate descriptions and measured history therefore refer
to the actual active branch.

Public selection demonstration labels are deliberately disclosed to the decision
model. Gold is never passed to the task LM, and neither held-out examples nor
held-out scores are included in any selector context. Whole-program scores are
explicitly labeled as such; they do not establish a child's causal contribution.
Unmeasured candidates remain unknown. The context does not prescribe invented
probabilities or force a preferred architecture.

The ``decision-no-history`` ablation uses the same task brief, candidate source,
descriptions, model, seeds and budget, but omits completed-trial history. It still
sees earlier choices in the current trial. This compares context policies without
changing the registry or adding another optimizer.

Install, inspect and run
------------------------

From the repository root, inspect the installed recipe offline:

.. code-block:: powershell

   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision

Prepare the model in the separate GPU service from :doc:`index`:

.. code-block:: powershell

   docker start dspy-cookbook-ollama

   docker exec dspy-cookbook-ollama ollama pull hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M

Create an ignored ``.env`` containing your OpenRouter ``OPENAI_API_KEY``. The
following command explicitly makes local task calls and paid OpenRouter calls;
it is a fresh generic-endpoint run, not an exact repeat of the historical
LiteLLM/Ollama generation path:

.. code-block:: powershell

   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision `
     --run --env-file .env --decision.api-key-env OPENAI_API_KEY `
     --task.base-url http://127.0.0.1:11435/v1 `
     --decision.base-url https://openrouter.ai/api/v1 `
     --decision.model openai/gpt-4.1-mini `
     --verify-pinned-ollama --openrouter-catalog `
     --policies random,tpe,decision,decision-no-history `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --call-penalty 0 `
     --output evidence/cookbook-decision-reproduction

The console entry point is ``dspy-cookbook-decision``. Absolute project, env-file
and output paths also work when launching outside the checkout. Use a fresh
output directory when changing settings; existing artifacts are rejected unless
``--overwrite`` is explicit. Default invocation stays offline. Defaults preserve
8/16 rows, 8 trials, seed 7 and all four policies; the fresh default output root
is ``evidence/cookbook-decision-runs``.

Each policy evaluates three enqueued reference configurations and five sampled
trials on eight selection rows, with at most 64 selection metric calls. The
semantic policies therefore actually invoke the decision model after the
reference observations. At most three structural decisions are needed per trial
for this finite portfolio. Held-out assessments run after selection and cannot
select another winner. The selector is not called during final assessment or
architecture reconstruction.

Current task defaults use temperature 0, provider seed 7 and 256 output tokens;
the selector defaults use temperature 0, 384 output tokens, no generation seed,
no HTTP retries, a 90-second timeout and no response cache. Model settings are
explicit configuration, not dimensions of structural search. Server context
configuration is provider-specific. Selection context is bounded to
24,000 serialized characters, including mandatory fields. Oversize or invalid
evidence fails explicitly; there is no silent random fallback.

The historical task route used ``litellm``/``ollama_chat`` with a 4096-token
context. Its pinned capability lookup needed scoped ``OLLAMA_API_BASE`` and
``LITELLM_MODE=PRODUCTION`` settings; the original provider helper and evidence
retain that history. An incomplete earlier control waited on port 11434 before
the endpoint correction, without beginning held-out assessment or decision
sampling. Current common execution uses native ``lm15``/OpenAI-compatible Chat
Completions and does not use that environment workaround. Its offline tests do
not establish live generation equivalence or repeat the historical measurements.
The explicit GGUF verification pins weights only; use archived historical
sources for the exact recorded provider protocol.

Build the sampler through the public API
----------------------------------------

The live runner adds reports and comparison policies around this ordinary setup.
The following fragment assumes ``selection``, ``provenance``, ``task_identity``
and independently configured ``task_lm`` / ``decision_lm`` from the runner:

.. code-block:: python

   import dspy
   import optuna

   from dspy_structure import (
       DecisionSampler,
       OptunaHistoryMiddleware,
       ProgramDescriptionMiddleware,
       SourceCodeMiddleware,
       StructuralOptimizer,
   )
   from dspy_structure_cookbook_boolq import build
   from dspy_structure_cookbook_decision.context import (
       CompactHistoryMiddleware,
       TaskContextMiddleware,
   )

   recipe = build()

   sampler = DecisionSampler(
       lm=decision_lm,
       history=False,
       middleware=[
           OptunaHistoryMiddleware(max_trials=4),
           CompactHistoryMiddleware(),
           ProgramDescriptionMiddleware(),
           SourceCodeMiddleware(max_chars=1600),
           TaskContextMiddleware(
               selection,
               provenance,
               task_model=task_identity,
               call_penalty=0,
           ),
       ],
       seed=7,
       max_context_chars=24000,
   )

   study = optuna.create_study(direction="maximize", sampler=sampler)

   for params in recipe.references.values():
       study.enqueue_trial(params)

   optimizer = StructuralOptimizer(
       registry=recipe.registry,
       metric=recipe.metric,
       num_threads=1,
       study=study,
       max_full_evals=8,
       track_stats=True,
   )

   with dspy.context(
       lm=task_lm,
       adapter=dspy.JSONAdapter(),
   ):
       compiled = optimizer.compile(
           recipe.student,
           valset=selection,
           n_trials=8,
       )

   print(study.best_params)

This fragment uses pure accuracy scoring. The shared runner additionally supports
the existing cookbook's scalar call penalty:
``quality_percent - call_penalty * mean_logical_lm_calls``. It reports quality
separately so a cost-weighted objective cannot be mistaken for accuracy.

Read the measured evidence
--------------------------

Fresh execution writes a report under each policy directory of its chosen
output root. The retained historical evidence lives at:

.. code-block:: text

   evidence/cookbook-decision/
     environment.json
     comparison.csv
     random/boolq/random-seed7.json
     tpe/boolq/tpe-seed7.json
     decision/boolq/decision-seed7.json
     decision-no-history/boolq/decision-no-history-seed7.json

Inspect ``context_records`` alongside each trial's ``semantic_decisions`` to see
the evidence, normalized probabilities and actual weighted selection. Contexts
for later trials should reflect completed selection observations; nested choices
also see the root and any earlier sibling choice. The recorded
``decision_calls_selection`` and ``decision_calls_after_assessment`` establish
whether held-out evaluation/replay stayed selector-free.

``selector`` reports decision invocations, logical LM starts, available token
usage and a dollar estimate using the recorded public price snapshot. That
estimate is not an invoice: it excludes unreported usage/fees and may overestimate
cached input billing. Task calls and selection metric calls remain separately
reported. A failed study retains captured context and observed selector usage
before propagating the error.

All four historical final policies completed on 27 November 2026 with the pinned Hugging Face
artifact and ``openai/gpt-4.1-mini``. Each used eight selection rows, sixteen
held-out rows and eight trials including the three references. All selected the
direct program, scoring **75% held-out accuracy at one task call per example**.
There was no held-out gain over the direct baseline in this small experiment.
Direct was enqueued first; retaining it on a tie is not a learned cost preference.
This portfolio has seven complete configurations over two choice levels. With
the winner supplied as the first reference, these runs do not measure how
efficiently any sampler discovers an initially unknown winner.

.. list-table:: Real selector work, separate from task-model calls
   :header-rows: 1
   :widths: 24 12 12 28 24

   * - Policy
     - Held-out %
     - Selector calls
     - Prompt / completion tokens
     - Estimated US dollars
   * - Random
     - 75
     - 0
     - 0 / 0
     - 0
   * - TPE
     - 75
     - 0
     - 0 / 0
     - 0
   * - Decision with history
     - 75
     - 10
     - 25,837 / 523
     - 0.0111716
   * - Decision without history
     - 75
     - 9
     - 19,346 / 469
     - 0.0084888

The thirty-two trials used **256 selection metric calls** and their separate
final assessments used **256 metric calls**. Task callbacks counted **920 logical
calls**, including cache hits, across all four policies. That total was 224 for
each native control, 240 with history and 232 without history: the same metric
budget does not imply the same number of task-model calls. No predictions failed.
All four selected programs passed model-free topology replay, and selector call
counts were unchanged throughout held-out assessment and reconstruction.

Both the direct and decomposed fixed references scored 75% held-out; the
three-stage reviewed reference scored 43.75% while using three calls. Search
therefore had alternatives that were equally accurate or worse on these rows.
These reference assessments did not choose a new winner.

A concrete nested decision illustrates the mechanism. At trial 3's evidence slot,
the history-enabled model assigned 75% to ``supporting-quotes`` and 25% to
``counter-evidence``. The seeded weighted draw selected ``counter-evidence``;
the resulting configuration scored 75% on selection data. Without history, the
model assigned those candidates 100% and 0%, so the same slot selected
``supporting-quotes``, also scoring 75%. Sampling weights are different from
taking the highest-probability label; zeros can block exploration of a registered
alternative.

Later, the full-context policy measured a ``reviewed`` program at 62.5% in trial
6. At the next root decision its generated probability for ``reviewed`` fell
from 20% to 5%, while ``direct`` rose from 60% to 75%. The middleware supplied
the completed outcome; no model weights or numerical update algorithm changed.
These are observed context/probability traces, not proof of useful causal
attribution or a general history advantage. Neither policy improved held-out
quality here.

Download the :download:`comparison CSV <../../evidence/cookbook-decision/comparison.csv>`,
:download:`environment/source fingerprints <../../evidence/cookbook-decision/environment.json>`
and :download:`acceptance audit <../../evidence/cookbook-decision/acceptance-audit.json>`.
The audit verifies actual probability/draw/parameter correspondence, selection-only
context, completed-trial history, matched protocols, all per-row scores/budgets
and selector-free final assessment/replay. Raw context and trial records are in:

* :download:`Random <../../evidence/cookbook-decision/random/boolq/random-seed7.json>`.
* :download:`TPE <../../evidence/cookbook-decision/tpe/boolq/tpe-seed7.json>`.
* :download:`Decision with history <../../evidence/cookbook-decision/decision/boolq/decision-seed7.json>`.
* :download:`Decision without history <../../evidence/cookbook-decision/decision-no-history/boolq/decision-no-history-seed7.json>`.

The separate paid :download:`provider compatibility spike
<../../evidence/cookbook-decision/provider-spike.json>` reports 477 prompt and 47
completion tokens outside the table. Its two-candidate input and supplied
validation figures are illustrative transport-test inputs, not benchmark evidence.
The final table's selector estimate totals US$0.0196604. A prior completed
comparison, made before the explicit dotenv-isolation guard, is preserved with
its source and hashes in the :download:`earlier-comparison manifest
<../../evidence/cookbook-decision/pre-env-isolation/manifest.json>` and
:download:`earlier CSV <../../evidence/cookbook-decision/pre-env-isolation/comparison.csv>`.
It also selected direct programs at 75% held-out, with a US$0.0195316 selector
estimate. This is a setup-verification repeat on the same rows and cache, not an
independent statistical replication or a discarded unfavorable result.

Across both completed comparisons and the compatibility spike, the combined
published-rate estimate is approximately **US$0.0395**, before unreported usage
or fees. Only the final run used for the table matches the current guarded
historical configuration/source fingerprints. The refactor makes no new live
measurement. The :download:`capability-origin spike
<../../evidence/cookbook-decision/capability-origin-spike.json>` checks the standard
local endpoint setting and is not a quality measurement.

Interpretation limits
---------------------

One seed and sixteen held-out rows cannot establish a reliable search advantage.
A context-conditioned model may concentrate on an early winner, miss a useful
untried branch, or overfit a small selection sample. Generative probabilities
can be badly calibrated, and a zero-probability alternative cannot be drawn.
Comparing full context with no history tests this particular pipeline, not the
general value of semantic optimization.

Local task responses may be cached across policies; decision responses are
uncached. Logical calls include cache hits, and warm wall times do not measure
an unbiased cold-run speed advantage. This recipe's official Hugging Face GGUF
is a different pinned artifact from the earlier five-task Ollama library model;
use its own Random/TPE controls when comparing quality. Public benchmark material
may also have appeared during either model's pretraining.
