How the cookbook measures a program
===================================

The cookbook asks a narrow question: with a fixed model, portfolio, development
sample and selection budget, which conditional DSPy program does native search
select, and how does that fixed program perform on separate rows? A deeper
program is not assumed to improve quality. Model parameters, demonstrations,
candidate source code and the dataset are not optimized.

This is an exploratory engineering demonstration, not a claim of research
superiority or a compute-matched benchmark. Refer to :doc:`results` for the
actual completion state and measured values. Commands and planned conditions
are not substitutes for completed reports.

The current independent libraries use typed Pydantic CLI settings and generic
OpenAI-compatible endpoints. The refactor ran offline checks only. Historical
provider routes and measurements below remain labeled as historical; a new
configuration or transport requires its own live validation before its results
can be called a reproduction. See :doc:`configuration` for current settings.

Historical sources and the workspace migration
----------------------------------------------

The retained ten local-model reports were measured before the cookbook became
six installable projects: shared support plus five task libraries. Their raw
JSON records are unchanged. The :download:`source-snapshot manifest
<../../evidence/cookbook/source-snapshot/manifest.json>` identifies the exact
original ten ``examples/cookbook/*.py`` files by SHA256 and preserves their
bytes. The snapshot also contains the original ``pyproject.toml`` and
``uv.lock``, the measured environment record and an
:download:`installed-version fingerprint
<../../evidence/cookbook/source-snapshot/environment/fingerprint.json>`.
Historical report hashes and core-source hashes make this boundary auditable.

Current cookbook applications import ``dspy_structure_cookbook`` and the five
``dspy_structure_cookbook_<task>`` libraries. Moving classes changes their Python
module identities even when prompts and dataflow are preserved. Use the archived
sources and environment for historical source reproduction; use a fresh study
and output directory for a new run of the installed projects. The intermediate
``examples.cookbook.*`` forwarding entry points have been removed. Their original
historical sources remain only in the archived snapshot. Packaging does not
update the prior measured scores or establish an additional experiment.

Data separation and task metrics
--------------------------------

Each ``dspy_structure_cookbook_<task>.data`` module owns its public dataset
repository, exact Hugging Face revision, row conversion and deterministic metric.
Shared ``data.py`` applies the recipe's explicit ``DatasetSpec`` to generic
sampling/provenance behavior. Sampling is seeded, and reports retain the
source split, selected row indices, example identifiers, input hashes and
content hashes. Dataset dependencies are imported only when loading data;
metrics, recipe imports and offline materialization do not require them.

AG News and GSM8K draw selection and held-out examples from their designated
train/test splits. SST-2 and BoolQ use disjoint samples of their labeled
validation splits. SQuAD also uses a labeled validation split, with normalized
passage contexts kept disjoint between selection and held-out partitions.
Normalized duplicate inputs are excluded across partitions for every task.
This is a cookbook partition, not a claim that an official hidden test set was
evaluated.

Only ``context`` and ``question`` are marked as model inputs. Gold answers,
alternate acceptable answers and provenance remain available to the metric,
but are not passed into any module. The runner constructs the held-out
partition before search for reproducibility, then leaves it out of selection,
scoring callbacks and winner selection. No held-out model evaluation begins
until compilation has finished.

Quality uses native ``dspy.Evaluate`` percentages:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Task
     - Deterministic per-example metric
   * - SST-2, AG News, BoolQ
     - Accuracy after documented case, whitespace and outer-punctuation
       normalization. Other labels score zero.
   * - GSM8K
     - Numeric exact match using finite decimal values, without evaluating
       generated code. Gold worked solutions are not model inputs.
   * - SQuAD
     - Maximum normalized token F1 over acceptable gold answers, with
       official-style case, punctuation and article normalization. Auxiliary
       normalized exact match is reported separately.

Failed predictions receive native evaluation's zero failure score. The runner
counts them and records a per-row failure marker; SQuAD's auxiliary exact match
is also zero for a failed prediction. A successfully parsed but incorrect
answer remains an ordinary zero or partial-credit observation.

Fixed portfolios and real hierarchies
-------------------------------------

Every recipe has three registered root alternatives: ``direct``, ``decomposed``
and ``reviewed``. The latter two are actual programs with intermediate
predictions and distinct dataflows, rather than labels on a simulated score.
Each recipe exposes at least two registered alternatives at a child contract.
Native ``Predict`` and, in the reasoning recipes, native ``ChainOfThought``
perform the LM work.

Registration is explicit and isolated. A recipe's ``build()`` creates its own
``ComponentRegistry`` and returns an ordinary ``dspy.Predict(RootSignature)``
student. Native and ``TypedModule`` contracts establish eligible choice
locations. A selected parent introduces only its active descendants. Fixed
internal native predictors are executable leaves, so they do not recursively
reselect their surrounding implementation.

Reference maps contain the root and every active child choice. The runner
enqueues all three complete maps into the same native Optuna study used for
search. They consume selection trials and metric calls; they are not three
unbudgeted preliminary baselines. All candidate implementations, including
the direct baseline, share the same model configuration.

Selection protocol and budget
-----------------------------

The final experiment protocol requests the following conditions for both
samplers and all five tasks. Completion and results must be established by
the retained reports.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - Value
   * - Selection rows
     - 8
   * - Held-out rows
     - 16
   * - Trial cap
     - 8, including the three enqueued references
   * - Seed
     - 7
   * - Search policies
     - Native ``TPESampler`` and native ``RandomSampler``
   * - TPE startup setting
     - ``n_startup_trials=2``
   * - Default call penalty
     - 0
   * - Selection metric-call limit
     - 64 per task/policy run
   * - Held-out assessments
     - Three fixed references and the fixed selected program

The first three trials evaluate the supplied direct, decomposed and reviewed
configurations. Five later trials can vary active choices. With TPE, the three
completed reference observations already exceed its startup setting, so the
later trials use native adaptive TPE sampling. With Random, later trials use
native random sampling. Duplicate architectures are permitted and remain
visible in the trial records.

The runner passes ``max_full_evals=8`` and ``n_trials=8`` to the existing
``StructuralOptimizer``. The custom scorer reserves a conservative bound of
one metric call per selection example, then charges calls through the normal
metric-budget wrapper. Consequently, eight complete evaluations of eight
examples use at most 64 metric calls. Prediction failures can reduce the
number of metric invocations actually made; the trial cap still prevents
unbounded retrying of failed programs.

Metric calls are not LM calls. A successful three-stage program usually uses
three logical LM calls for each one metric invocation. The separate held-out
assessments do not consume the selection budget; their metric and model costs
are reported separately. At 16 held-out rows, the four fixed assessments can
make up to 64 held-out metric calls. These extra assessments do not update the
study or choose another winner.

Optional quality/call tradeoff
------------------------------

The default selection objective is the recipe's quality percentage. A
preselected ``--call-penalty`` changes the scalar selection objective to:

.. code-block:: text

   quality_percent - call_penalty * mean_logical_lm_calls

For example, a penalty of ``0.5`` subtracts half a percentage point per mean
logical LM call per example. The held-out accuracy, numeric exact match or F1
metric itself remains unchanged. This values the number of logical calls; it
does not price actual tokens, electricity, latency or HTTP requests.

Choose the penalty before examining held-out outcomes, and use a separate
output directory:

.. code-block:: powershell

   uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq `
     --run --task.base-url http://127.0.0.1:11435/v1 --task.model qwen2.5:3b `
     --selection-size 8 --test-size 16 --trials 8 --seed 7 `
     --sampler tpe --task.max-tokens 256 --call-penalty 0.5 `
     --output evidence/cookbook-cost

This is an opt-in live command. Reusing a held-out partition to tune the
penalty, prompts or portfolio turns it into development data; a new output
directory alone does not restore its independence.

Native model route and output bounds
------------------------------------

The historical final runner used the standard DSPy ``LM`` interface with
``ollama_chat/qwen2.5:3b`` through the standard LiteLLM engine. It supplies the
Ollama origin as ``api_base``, ``temperature=0``, seed 7,
``max_tokens=256``, ``num_ctx=4096``, ``num_retries=0`` and a 120-second
request timeout. Native ``JSONAdapter`` handles task signatures. There is no
custom model client, sampler or optimization engine.

The historical provider dependency was LiteLLM 1.111.0. The recorded separate
GPU service used Ollama 0.40.18, the pinned container
image and an RTX 2070 SUPER with 8 GB VRAM. Each historical report records the actual
model tag and digest, server version, generation settings and Python/DSPy/
Optuna versions. A seed and zero temperature do not guarantee bit-for-bit
provider reproducibility across different hardware or server versions.

A real 32-token route check is retained in
``evidence/cookbook/token-bound-spike.json``. It reports 32 completion tokens
for ``max_tokens=32`` on the standard ``ollama_chat`` route. This checks the
selected provider's token-limit mapping before the final protocol uses its
256-token setting; it is not a quality measurement.

An earlier preliminary run used DSPy's LM15 engine through Ollama's
OpenAI-compatible endpoint. Its arithmetic request did not respect the intended
output bound, and the dedicated service stopped with exit code 255. Those
interrupted preliminary reports were archived under the ignored
``.cookbook-cache/interrupted-lm15`` directory. They are excluded from final
comparison evidence. The final route, generation conditions and separate cache
namespace are recorded explicitly so preliminary output cannot be presented
as a completed final experiment.

The refactored common runner deliberately uses native ``lm15`` with a
configurable OpenAI-compatible Chat Completions endpoint and ``JSONAdapter``.
It does not make Ollama capability/digest calls or set provider environment
variables. Its provider-boundary tests are offline; they do not re-establish the
historical live token-limit spike, prove that every compatible server honors
generation settings, or replace the archived final measurements. For exact
historical source/protocol reproduction use the preserved snapshot; for a fresh
endpoint, verify its actual behavior in a separately authorized live check.

Calls, cache, tokens and elapsed time
-------------------------------------

The runner uses a native DSPy callback to count logical LM starts and failures.
This counter includes native cache hits. It avoids treating cached inference
as a zero-call architecture when applying the optional call penalty.

Historical native DSPy request caching was shared within
``.cookbook-cache/<model-digest-prefix>-ollama-chat``. Cache keys retained the
native request semantics; references, trials and policies may reuse identical
requests. A final selected architecture can therefore benefit from cache
entries created while assessing a reference or another policy.

The report distinguishes:

* ``logical_lm_calls``: native callback-counted attempts, including cache hits.
* ``failed_logical_lm_calls``: LM attempts ending with an exception. A later
  parsing failure can still follow a successful LM call.
* ``successful_calls_with_usage``: successful native history entries with a
  nonempty usage report.
* ``cache_or_unreported_usage_calls``: history entries whose usage is empty;
  these are not asserted to be confirmed cache hits.
* ``prompt_tokens_reported`` and ``completion_tokens_reported``: sums only
  from available provider usage. Failed calls can have no usage record.
* ``elapsed_seconds``: observed wall time for that assessment, including its
  actual cache and model-loading state.

HTTP requests are not separately instrumented. Historical HTTP retries were
disabled; fresh runs expose the native retry count as an explicit LM setting.
Token totals do not include invented estimates for missing usage. Warm-cache
elapsed time and token totals must not be interpreted as an unbiased cold-run
latency or compute comparison. The logical-call count describes program cost
consistently across the policies, while the reported usage describes what the
provider actually disclosed in that particular run.

Failed requests can be attempted again by a later architecture assessment even
when successful requests are cached. Their later outcome need not be identical.
This is another reason to retain each policy's own measured baseline and avoid
claiming a causal search-policy comparison from one warm-cache seed.

Read a report and replay its architecture
-----------------------------------------

Reports are written during the experiment and become final only at
``status="complete"``. ``trials`` retains native trial numbers, states,
parameters, objectives, metric calls and scoring observations.
``heldout_references`` and ``heldout_selected`` retain per-row predictions,
scores, failures and measured usage. ``heldout_delta_vs_direct`` is a quality
percentage-point difference, not the penalized selection objective.

After held-out assessment, the runner reconstructs the chosen program from
the exact active ``best_params``. It records two separate checks: a fresh
program was materialized without another model call, and its native module
topology matches the selected program. ``replay_verified`` is their
conjunction. This does not claim that another stochastic model execution
would return identical answers; reconstruction itself runs no inference.

The same architecture can be materialized offline:

.. testcode::

   from dspy_structure_cookbook_ag_news import build
   from dspy_structure import resolve_program

   recipe = build()

   params = dict(recipe.references["reviewed"])

   program = resolve_program(
       recipe.student,
       registry=recipe.registry,
       params=params,
   )

   assert len(program.predictors()) == 3
   print(type(program).__name__)

.. testoutput::

   DraftThenVerify

For a saved report, use its ``best_params`` with the matching recipe code and
registry. This materializes the architecture; it does not reload trial
observations, cached answers or a trained model. The compiled result supports
ordinary native DSPy inference and serialization.

Limits on interpretation
------------------------

There is one seed and only 16 held-out rows per task/policy run. On the
classification tasks, one changed example moves accuracy by 6.25 percentage
points. More complex architecture selection on eight development examples can
overfit that sample. SQuAD token F1 also gives partial credit, so its movements
need not be whole-example increments.

The models may have encountered public benchmark material during pretraining;
this experiment does not establish training-data independence. Strategies use
the same model, so their intermediate opinions are correlated. Different
topologies consume different numbers of calls and output tokens. The optional
call penalty addresses only one part of that cost, and shared caching further
limits elapsed-time comparisons.

Keep the fixed protocol and every completed result, including ties,
regressions and prediction failures. Do not select a new winner after reading
held-out rows, retune a recipe against those same rows, or present an
interrupted preliminary report as a final comparison. Any observed gain is
evidence about this recorded small experiment, not proof that hierarchy or a
particular search policy is generally superior.
