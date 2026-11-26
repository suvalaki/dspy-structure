DSPy Structure documentation
============================

Build ordinary DSPy programs, register alternative implementations for their
nominal signature types, and optimize the resulting conditional architecture.
The compiled result is a native DSPy module with no search runtime at inference.

Native predictors expose their contracts through ``signature``. Declare ordinary
composites with ``TypedModule[YourSignature]``; eligible typed and native children
are discovered recursively. Legacy signature/``Annotated`` declarations and
restricted static forwarding inference remain supported. Automatic discovery
is enabled by default. ``ModuleChoice`` remains the lower-level API for candidate
restrictions and explicit selection sharing.

.. toctree::
   :maxdepth: 2
   :caption: Learn and apply

   quickstart
   guides/composition
   guides/search
   guides/semantic
   guides/scoring
   guides/persistence
   guides/troubleshooting
   EXAMPLES

.. toctree::
   :maxdepth: 2
   :caption: Reference and maintenance

   reference/index
   reference/parameters
   development

Runtime pins are DSPy 3.5.0, Optuna 5.1.0 and NumPy 2.5.5 on Python 3.12–3.13.
Guides use deterministic task modules and explicitly labeled semantic HTTP mocks.
Live-provider snippets are opt-in instructions and are never executed by doctests.

* :ref:`genindex`
* :ref:`search`
