DSPy Structure documentation
============================

Build ordinary DSPy programs, register alternative implementations for their
nominal signature types, and optimize the resulting conditional architecture.
The compiled result is a native DSPy module with no search runtime at inference.

Native predictors expose their contracts through ``signature``. Declare ordinary
composites with ``TypedModule[YourSignature]`` and enroll alternatives with
``@register``. Omitting the optimizer's registry uses that package registry;
explicit registries remain isolated. Eligible typed and native children
are discovered recursively. Legacy signature/``Annotated`` declarations and static forwarding inference
are deprecated; see the migration guide. Automatic discovery
is enabled by default. ``ModuleChoice`` remains the lower-level API for candidate
restrictions and explicit selection sharing.

Begin with the three arithmetic replacement lessons in :doc:`quickstart`, then
follow :doc:`guides/workflow`. That route separates defining the search space,
objective and bounds from running/rerunning search, using the selected program
and inspecting optimization records. The cookbook assembles these APIs into
complete experiments; the basic examples remain small teaching companions.

.. toctree::
   :maxdepth: 2
   :caption: Learn and apply

   quickstart
   guides/workflow
   guides/api_layers
   guides/composition
   guides/search
   guides/scoring
   guides/semantic
   guides/persistence
   guides/document_review
   cookbook/index
   guides/troubleshooting
   guides/migration
   EXAMPLES

.. toctree::
   :maxdepth: 2
   :caption: Reference and maintenance

   reference/index
   reference/parameters
   development
   releases/0.1.0rc2
   releases/0.1.0rc1

Runtime pins are DSPy 3.5.0, Optuna 5.1.0 and NumPy 2.5.5 on Python 3.12–3.13.
Guides use deterministic task modules and explicitly labeled semantic HTTP mocks.
Live-provider snippets are opt-in instructions and are never executed by doctests.

* :ref:`genindex`
* :ref:`search`
