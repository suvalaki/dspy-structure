Measured results and what they mean
====================================

.. note::

   This page records historical 0.1 measurements and protocol. The 0.2 breaking
   construction migration preserves raw reports/source snapshots and adds no
   live measurement. Current construction/settings are described in
   :doc:`configuration`; use archived source for historical reproduction.

All five tasks completed with both native TPE and Random search on 27 November
2026. These are real local Ollama measurements, using ``qwen2.5:3b`` on an
RTX 2070 SUPER. Every run used eight selection rows, sixteen separate held-out
rows, eight trials including the three references, seed 7 and no call penalty.
The model, generation limits and portfolios were fixed before the final runs.
See :doc:`methodology` for the complete protocol and preliminary-run exclusion.

These measurements predate the split into installable recipe libraries. Their
raw reports remain unchanged; the :download:`source-snapshot manifest
<../../evidence/cookbook/source-snapshot/manifest.json>` identifies the exact
original sources and dependency environment. The later OpenRouter experiment
has its own model artifact, matched controls and results in :doc:`decision`.
The subsequent independent-library/settings refactor ran offline validation
only. Current generic endpoint commands are new runs, not additional measured
evidence or assertions of identical provider behavior.

The selected programs did **not improve held-out quality over the direct
baseline** in this small experiment. Some hierarchical reference programs did
better than direct answering, while others did worse and used more calls.
Those reference assessments are diagnostics; they did not choose a new winner.

Selected programs versus direct answering
-----------------------------------------

Quality is accuracy for SST-2, AG News and BoolQ; numeric exact match for GSM8K;
and token F1 for SQuAD. All values are percentages. The call columns count mean
logical LM starts per example, including cache hits and failed attempts.

.. list-table:: Held-out quality and selected-program cost
   :header-rows: 1
   :widths: 18 15 17 16 18 16

   * - Task
     - Direct %
     - TPE selected %
     - TPE calls
     - Random selected %
     - Random calls
   * - SST-2
     - 75.00
     - 75.00
     - 1
     - 75.00
     - 1
   * - AG News
     - 68.75
     - 68.75
     - 1
     - 68.75
     - 1
   * - BoolQ
     - 62.50
     - 62.50
     - 1
     - 62.50
     - 1
   * - GSM8K
     - 18.75
     - 18.75
     - 3
     - 18.75
     - 2
   * - SQuAD
     - 100.00
     - 100.00
     - 1
     - 100.00
     - 1

Both policies selected ``direct`` for four tasks. For GSM8K, TPE selected
``reviewed`` with reasoned draft, critic and correction children. Random selected
``decomposed`` with a brief plan and direct solver. Their selection scores rose
from the direct baseline's 0% to 50% and 37.5%, respectively. Both then scored
18.75% on held-out rows, matching the one-call baseline while requiring three
and two logical calls. Random's selected program had three failed predictions;
TPE's selected program had none. Failed predictions count as zero.

These results illustrate selection-sample overfitting and a cost tradeoff. They
do not establish that either search policy is generally better. Native Optuna
keeps the first best trial on a tie, and direct answering was enqueued first.
Selecting direct on a tie is therefore not evidence of a learned cost preference.

What the fixed hierarchies changed
----------------------------------

The following are the three prespecified reference maps assessed during each
TPE run. Successful executions use one, two and three logical calls for direct,
decomposed and reviewed programs. A reference fixes every active child choice;
it is not the best possible version of that root.

.. list-table:: TPE-run fixed-reference held-out quality
   :header-rows: 1
   :widths: 25 25 25 25

   * - Task
     - Direct %
     - Decomposed %
     - Reviewed %
   * - SST-2
     - 75.00
     - 68.75
     - 68.75
   * - AG News
     - 68.75
     - 62.50
     - 56.25
   * - BoolQ
     - 62.50
     - 75.00
     - 62.50
   * - GSM8K
     - 18.75
     - 18.75
     - 25.00
   * - SQuAD
     - 100.00
     - 81.35
     - 85.94

* **Sentiment:** extra analysis lowered this sample's accuracy by 6.25 points
  while doubling or tripling calls. The direct development score was already
  100%, so further search could not demonstrate a development-score gain.
* **News:** the two- and three-stage references fell by 6.25 and 12.5 points.
  More intermediate predictions did not provide an improvement on these rows.
* **Boolean QA:** evidence-first answering improved the reference score by
  12.5 points for twice the calls. Search still selected direct answering from
  the development sample. The higher held-out reference score is not used for
  retrospective reselection.
* **Arithmetic:** the fixed draft/critique/correct reference improved by 6.25
  points. TPE selected different children under the same ``reviewed`` root and
  did not retain that improvement. Root identity alone does not identify a
  complete hierarchical program.
* **Extractive QA:** direct answering reached 100% F1 on these sixteen rows;
  the two-stage and reviewed references scored 81.35% and 85.94%. This is a
  small-sample ceiling, not full-dataset SQuAD performance.

The arithmetic assessments also produced Ollama token-repeat aborts and output
truncation warnings under the fixed 256-token generation bound. The completed
reports retain twelve failed predictions across all held-out assessments,
including repeated assessments of the same rows. They are not dropped or
replaced with a more favorable model run. Portfolios also differ in their
handwritten instructions, so the comparison does not isolate topology from
prompt wording.

Budgets and reproducibility
---------------------------

The ten studies completed **80 selection trials and 640 selection metric
calls**. Their separate final assessments made **628 metric calls**; twelve
forward failures occurred before a metric could run. Across selection and final
assessment, callbacks counted **2,416 logical LM calls**. These counts include
cache hits, and repeated assessments are not independent new dataset examples.
All ten selected architectures passed fresh, model-free materialization and
native module-topology replay checks.

TPE ran before Random using a shared native request cache. Many later calls
therefore reused successful responses; failed calls could be attempted again.
Neither cached wall time nor reported token totals supports a cold-run speed or
compute advantage claim. ``strategies.csv`` exposes usage-bearing calls,
cached-or-unreported usage, failures and observed elapsed seconds separately.

There is only one seed and sixteen held-out rows per task. One classification
answer changes accuracy by 6.25 points. These measurements demonstrate working
structural selection, conditional child choices, real intermediate dataflow,
budget enforcement and generalization limits. They do not demonstrate a
reliable quality improvement. Increasing the independent selection sample,
replicating seeds and reserving fresh final data would be necessary before
making a stronger empirical claim. No such extra experiments are claimed here.

Inspect or reproduce the evidence
---------------------------------

The full ten-row :download:`comparison CSV <../../evidence/cookbook/comparison.csv>`
and forty-row :download:`strategy CSV <../../evidence/cookbook/strategies.csv>`
are generated from complete reports. The :download:`acceptance audit
<../../evidence/cookbook/acceptance-audit.json>` records budget, per-row score,
failure, protocol, source-fingerprint and replay validation. The
:download:`environment record <../../evidence/cookbook/environment.json>`
includes dependency versions, model digest, container image, GPU and normalized
source-file hashes.

Raw task reports include exact sampled identities/content hashes, native trial
parameters/objectives, per-row predictions and failures, and both reference and
selected-program measurements:

* SST-2: :download:`TPE <../../evidence/cookbook/sst2/tpe-seed7.json>` and
  :download:`Random <../../evidence/cookbook/sst2/random-seed7.json>`.
* AG News: :download:`TPE <../../evidence/cookbook/ag_news/tpe-seed7.json>` and
  :download:`Random <../../evidence/cookbook/ag_news/random-seed7.json>`.
* BoolQ: :download:`TPE <../../evidence/cookbook/boolq/tpe-seed7.json>` and
  :download:`Random <../../evidence/cookbook/boolq/random-seed7.json>`.
* GSM8K: :download:`TPE <../../evidence/cookbook/gsm8k/tpe-seed7.json>` and
  :download:`Random <../../evidence/cookbook/gsm8k/random-seed7.json>`.
* SQuAD: :download:`TPE <../../evidence/cookbook/squad/tpe-seed7.json>` and
  :download:`Random <../../evidence/cookbook/squad/random-seed7.json>`.

Use archived sources for exact historical reproduction. Current :doc:`index` commands start a new experiment with a fresh output directory.
Regenerate tables without making any model calls:

.. code-block:: powershell

   uv run --locked --project cookbook/shared python -m dspy_structure_cookbook.summarize `
     --source evidence/cookbook `
     --output evidence/cookbook-summary

The summarizer rejects missing tasks, incomplete reports, selection budget
overshoot, missing reference assessments or failed replay checks. Model/runtime
changes and stochastic execution can change results despite identical seeds;
the retained records are the evidence for the numbers on this page.
