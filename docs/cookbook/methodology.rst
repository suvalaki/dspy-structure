Measure complete programs with explicit construction
======================================================

Every new run fixes its pre-existing portfolio, adapter initialization, dataset
revision/partition, metric and model settings before selection. Native Optuna
selects IDs through an ordinary objective; native DSPy evaluates the complete
constructed graph. No prompts, model weights, implementation source or portfolios
are generated/changed during structural selection.

The basic recipes and BoolQ decision application use the shared driver described
below. The :doc:`sampler_comparison` application has a separate paired native
study loop: it enqueues no reference winner and reports best score by attempted
trial. Its default limit is 39 native attempts, including failed/pruned trials.
Random/TPE may repeat; decision sampling excludes completed architectures and
can stop at full catalog coverage. An optional
predeclared accuracy target enables early stopping and trials-to-target; omitting
it leaves target metrics null. Lifecycle callbacks carry typed logging context
into trial, heldout and optimization records directly beneath one campaign study
run; native tracing supplies durations. Explicit ``StudyArtifactsCallback``
configuration enables terminal plots using recorded
incumbents, with aggregate support counts for partial or early-stopped runs.
Reports and enabled plots are saved locally and, with MLflow enabled, uploaded
by its callback as study-level artifacts without additional model calls. The
normal script/CLI constructs the local artifact callback explicitly; calling
``execute`` with no callbacks does not generate plots.

The comparison passes native task/decision cache booleans through, defaulting to
task True and decision False. All policies share fixed task generation settings
and the caller's native cache backend. The cookbook study script explicitly
configures that backend once before executing the campaign; generic ``execute``
and the core do not configure or reset it. In the documented three-seed campaign,
all nine sampler/seed studies use the same namespace for fixed models.
Sampler proposal seeds also identify paired data blocks. Each effective data
seed is ``(configured data_seed offset + sampler seed) % 2**32``; one pair of
partitions is loaded per block and reused by all three policies. Task generation
seed stays fixed. Repeated trials still execute native evaluation, metrics and enabled
article/reference trace hooks; only matching LM responses may be reused.
There is no whole-fitness or subtree cache, and historical uncached receipts
retain their original conditions.

Study JSON row counts describe sample sizes, not frozen data identities. Schema 5
records effective seeds and per-seed row IDs/hashes. The default official loader
varies samples within its original train/test partitions. The explicit script
``--data-file`` instead stratifies the cached selection+heldout pool into fresh
roles per seed, excluding reserved calibration rows. A caller-owned
``study.main(data_loader=...)`` loader receives that same effective seed.
Within-block selection/heldout rows are disjoint; overlap across seeds is allowed
and does not imply independent replicates. The running historical study retains
its fixed data and source conditions.

Data separation
---------------

Each task library owns its pinned DatasetSpec, source Row schema, conversions and
metric. Shared sampling is seeded and records row identities, content hashes and
provenance. AG News/GSM8K use designated train/test sources. SST-2/BoolQ use disjoint
labeled validation samples; SQuAD additionally excludes shared normalized passages.
Duplicate normalized inputs are excluded across selection and held-out rows.
Only context and question are model inputs; gold/reference answers remain metric
metadata. Held-out rows are never included in selector context or used to select
a winner.

Selection and initialization
----------------------------

Every recipe constructs a fresh explicit Registry and starts from root_signature.
Reference parameter maps enqueue the direct/decomposed/reviewed alternatives in a
fixed order. All compared samplers use the same IDs, ordered categorical domains,
root arguments, declarations/adapters and initialization. Registrations declare
fixed child contracts. Native selection/adapter dispatch resolves the complete
active program before constructors run. Each adapter consumes its preselected
children through Build.child and passes ordinary modules to its constructor.
Inactive adapters are not called. Native trial history, scalar objectives and
application observations are the evidence source.

The application objective evaluates quality through dspy.Evaluate and optionally
subtracts the declared call penalty. It counts logical model starts separately
from actual metric invocations and selector requests. Native trial count/time
are stopping controls; the nominal trials*selection_size metric bound is not a
hard token/monetary cap. Exceptions/failures remain reported rather than being
silently omitted. Equal scores keep the first winner, making reference order a
material part of the protocol.

The actual evaluated best object is retained deliberately. Only after selection
finishes does held-out assessment evaluate that winner and the fixed reference
programs. Reference diagnostics do not choose a replacement winner. A final
model-free FixedTrial rebuild checks topology from the same arguments/adapters;
it does not claim to restore evaluation-mutated state or stochastic responses.

Historical measurements
-----------------------

The retained local-model reports were measured on 27 November 2026 with the 0.1
construction API, pinned local Ollama model, eight selection rows, sixteen held-out
rows, eight trials and seed 7. Exact conditions and measured outcomes are in
:doc:`results`. The subsequent independent-library and breaking 0.2 migrations ran
offline engineering checks only and add no new measured performance evidence.

The original source bytes, manifests, environment fingerprints and report hashes
remain under evidence/cookbook/source-snapshot and evidence/cookbook-decision.
Use those archived sources/environment for historical reproduction. Current
settings and adapter identities differ; begin a fresh study/output directory for
new code. Preserving behavioral strategy alternatives does not make an old source
fingerprint or study compatible with this release.

Limits and interpretation
-------------------------

Small selection samples can overfit, and a larger hierarchy can add failure/cost.
Shared caches can affect elapsed time and provider usage. Seeds control native
sampling/partition choices but do not guarantee identical remote model evidence.
Neither categorical replay nor successful serialization proves task correctness.
Do not infer a component's causal contribution from a whole-program score.
Uniform mocked semantic evidence proves plumbing only. A positive comparative
claim requires an authorized matched experiment, with selector/reflection costs
and held-out policy made explicit.

Current DecisionSampler runs require a native decision model and consume its
System One probability response. Ordinary chat-generated confidence numbers are
not accepted, and no token-logprob mapping is provided. The historical OpenRouter
chat-selector demonstration is labelled separately in :doc:`decision`; its
outcomes are not evidence for native decision-model performance.
