BoolQ with a separate decision model
====================================

This application uses the BoolQ library's exact registered implementations and
initialization with native Random/TPE or ``DecisionSampler``. The task model
answers questions; a separate native DSPy decision model supplies rich ``Choice``
probabilities over fixed eligible IDs. It changes neither model weights nor the
portfolio, prompt code or constructor settings.

The decision project depends explicitly on core, shared support and BoolQ. Its
Pydantic ``DecisionSettings`` supplies independent task chat settings and native
System One decision settings. Imports/help/default inspection are offline, while
``--run`` and source/artifact options are explicit. See :doc:`configuration`.

Evidence supplied to decisions
------------------------------

Construction records signature fields/instructions, IDs/descriptions and the
current parameter identity. The sampler adds prior same-trial selections and a
bounded completed native history of configurations, objective values and explicit
observations. The application's typed task-context middleware adds task/metric
semantics and public selection demonstrations. Held-out rows are excluded.
The no-history ablation removes history while keeping the portfolio/initialization.

This composes the core typed decision middleware through ordinary Python. It
does not install a second pipeline engine or override DSPy's decision adapter.
Per-row outputs are not automatically present in native Evaluate's aggregate
score; observations must be supplied deliberately by the objective. Decision probabilities, selected
IDs, native trial records and separate task/selector costs remain inspectable in
reports. Probabilities come from the native decision endpoint and are not a
guarantee of calibration or correctness. The sampler validates and normalizes
them before a weighted draw. Ordinary chat clients and chat-generated confidence
numbers are rejected; there is no chat fallback or token-logprob mapping.

Historical measured demonstration
----------------------------------

The retained demonstration used content-pinned Qwen2.5-3B-Instruct GGUF Q4_K_M
weights through local Ollama and an independent OpenRouter chat model as selector. It
compared Random, TPE, full-context semantic decisions and a no-history ablation
on a small fixed selection/held-out sample. Those reports and source/environment
fingerprints are preserved under ``evidence/cookbook-decision``.

That selector generated probability numbers as chat output. It did not call a
native System One decision endpoint or extract token likelihoods. Those retained
results therefore do not establish native decision-model performance. The current
sampler requires a native decision model and cannot reproduce that chat-selector
protocol; use the archived sources when inspecting the historical demonstration.

They describe the recorded 0.1 implementation and provider protocol, not a new
0.2 experiment. The small measured sample showed no held-out improvement and
supports no general efficiency claim. Use archived sources/environment for
historical reproduction and a fresh study/output directory for current code.
The migration made no live calls or new benchmark campaign.

.. code-block:: powershell

   uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision --help

A real execution needs ``--run`` plus explicitly configured model endpoints and
any required credentials. Local models need no real API key. Never paste keys into
reports/source or infer them from an existing environment during offline
inspection. No service/model-catalog request is needed to construct either
client; provisioning and model identity verification remain explicit application
responsibilities.
