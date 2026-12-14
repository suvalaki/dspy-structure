DSPy Structure 0.2
==================

Select pre-existing implementations through explicit class/dependency
registrations and construction adapters in ordinary native Optuna objectives.
A root signature starts selection. All active structural IDs/adapters resolve
before implementation construction. Adapters then bind each implementation's own
arguments, optionally requesting named lazy resources shared within that build. The returned program executes ordinary DSPy/Python without a registry
or sampler at inference.

The public API has four names: ``Registry``, ``Build``, ``TypedModule`` and
``DecisionSampler``. DSPy owns inference/evaluation/serialization; Optuna owns
search, trials, sampling and storage. This breaking prerelease removes the older
graph-discovery and replacement API. See :doc:`releases/0.2.0rc3` before upgrading.

Learn in small steps
--------------------

Start with :doc:`quickstart`: a leaf with no constructor settings. Then follow
:doc:`guides/construction` through explicit settings, injected child strategies,
parent-derived values and heterogeneous adapter specialisations. Only then add
:doc:`guides/dependencies`: lazy shared resources, multiple named instances and
application-owned cleanup. :doc:`guides/search` connects construction to a native
objective; :doc:`guides/persistence` distinguishes the actual winner from replay.
The optional :doc:`guides/semantic` changes the decision mechanism over the same
choices. :doc:`EXAMPLES` links each stage to its executable lesson.
Then use :doc:`guides/middleware` to prepare typed decision calls with reusable
core stages and explicit application evidence.
Optionally compare presentation orders with :doc:`guides/decision_ensemble`.

.. toctree::
   :maxdepth: 2
   :caption: Learn in order

   quickstart
   guides/construction
   guides/dependencies
   guides/search
   guides/persistence
   guides/semantic
   guides/middleware
   guides/decision_ensemble
   EXAMPLES

.. toctree::
   :maxdepth: 1
   :caption: Complete applications

   cookbook/index

.. toctree::
   :maxdepth: 1
   :caption: Reference and maintenance

   reference/index
   guides/migration
   development
   releases/0.2.0rc3
   releases/0.2.0rc2
   releases/0.2.0rc1
   releases/0.1.0rc2
   releases/0.1.0rc1

Pinned runtime: DSPy 3.5.0, Optuna 5.1.0, NumPy 2.5.5; Python 3.12–3.13.
Executable lessons use deterministic modules or explicitly mocked provider
boundaries. Historical measured reports retain their exact recorded sources and
conditions; this migration adds no live benchmark result.

* :ref:`genindex`
* :ref:`search`
