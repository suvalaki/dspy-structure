Migrate deprecated APIs
=======================

.. deprecated:: 2026-11-27

   Legacy composite contracts, source-forwarding inference and compiler-owned
   compatibility methods are deprecated. They remain callable for migration in
   this release and are scheduled for removal in the next breaking release.
   Each use emits an actionable ``LegacyAPIWarning``. No removal date or released
   package version is implied by this development change.

The canonical workflow is native signatures/predictors, ``TypedModule[Signature]``
for composites, ``@register`` for enrollment and ``StructuralOptimizer.compile``.
See :doc:`../quickstart` and :doc:`api_layers`. These APIs do not emit legacy
warnings. Native ``dspy.Predict.signature`` remains supported: its metadata is an
upstream DSPy integration point, not a deprecated composite declaration.

Explicit ``ComponentRegistry``, ``ModuleChoice`` candidate restrictions/sharing,
``fixed`` boundaries, ``resolve_program`` and native Optuna hooks also remain
supported. Deprecation of old convenience routes does not remove advanced
composition or extension controls.

Replacement map
----------------

.. list-table:: Deprecated routes and canonical replacements
   :header-rows: 1
   :widths: 44 56

   * - Deprecated
     - Replacement
   * - Composite ``signature = MySignature``
     - Subclass ``TypedModule[MySignature]``.
   * - Parent ``Annotated[dspy.Module, MySignature]`` occurrence contract
     - Use a typed child implementation, or a typed wrapper around a native composite.
   * - ``forward -> Annotated[dspy.Prediction, MySignature]`` contract
     - Put the contract on the ``TypedModule`` base; return a native Prediction normally.
   * - Inferring a composite contract from its forward source
     - Declare ``TypedModule[MySignature]`` or mark nonreplaceable scaffolding with ``fixed``.
   * - ``StaticInferenceError``
     - Catch ``ContractError``; its ``path`` and ``reason`` attributes remain available.
   * - ``registry.strict_copy`` / ``registry._state_items`` imports
     - Use supported ``register_module`` and ``resolve_program`` operations; module-state internals are private.
   * - ``resolver.DecisionSpec`` import
     - Import the same supported metadata record from ``dspy_structure.decisions``.
   * - Sampler ``bind``, ``unbind``, ``register``, ``clear_trial``, ``get_diagnostics``
     - Supply ``DecisionSampler`` to ``StructuralOptimizer``; compilation owns its session lifecycle.
   * - ``DecisionContext.core()``
     - Use ``with_extension`` for context enrichment; core comparison is compiler bookkeeping.

Move the contract onto the class base
-------------------------------------

The old declaration put extension metadata in a conventional attribute:

.. code-block:: python

   class ExtractFacts(dspy.Module):
       signature = ExtractionSignature

       def forward(self, document):
           return dspy.Prediction(facts=extract(document))

The replacement declares the same nominal class through the generic base:

.. code-block:: python

   @register(id="extract-facts")
   class ExtractFacts(TypedModule[ExtractionSignature]):
       def forward(self, document):
           return dspy.Prediction(facts=extract(document))

The application still owns ``extract`` and its implementation semantics. Generic
typing neither rewrites the method nor verifies arbitrary task correctness.

Return annotations follow the same migration. Replace the Annotated return
contract with ``TypedModule[ExtractionSignature]`` and keep an ordinary
``-> dspy.Prediction`` return annotation if desired. A containing attribute can
retain a normal typing-only annotation such as ``extractor: ExtractFacts``.

For native composites such as ``ChainOfThought``, declare their external contract
on a typed wrapper and protect its internal implementation with ``fixed`` when
appropriate. There is no schema-based restoration of a transformed signature.

Replace implicit forwarding inference
-------------------------------------

A source-backed wrapper used to inherit the exact contract of its delegate:

.. code-block:: python

   class Wrapper(dspy.Module):
       def forward(self, x):
           return self.operation(x=x)

Declare ``class Wrapper(TypedModule[Transform])`` when the wrapper implements
``Transform`` and should participate in replacement. If the wrapper should stay
fixed while its typed children are optimized, pass ``fixed(wrapper)``. A complete
atomic implementation uses ``fixed(wrapper, descend=False)``. This also works in
interactive sessions without needing recoverable Python source.

The old restricted recognizer remains isolated in the compatibility layer. It
does not expand into general inference and is not loaded for canonical typed
programs. Successful use emits a migration warning; an unknown active contract
still raises ``ContractError`` rather than executing forward to guess its shape.

Verify compatibility warnings
-----------------------------

This test deliberately exercises one old declaration and checks its warning:

.. doctest::

   >>> import warnings
   >>> from dspy_structure import LegacyAPIWarning, TypedModule, resolve_program

   >>> class OldIdentity(dspy.Module):
   ...     signature = Transform
   ...
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x)

   >>> with warnings.catch_warnings(record=True) as recorded:
   ...     warnings.simplefilter("always", LegacyAPIWarning)
   ...     result = resolve_program(
   ...         OldIdentity(),
   ...         registry=make_registry(),
   ...         params={"root": "double"},
   ...     )

   >>> bool(recorded)
   True

   >>> all(issubclass(item.category, LegacyAPIWarning) for item in recorded)
   True

   >>> "TypedModule" in str(recorded[0].message)
   True

The migrated declaration runs with those warnings treated as errors:

.. doctest::

   >>> class Identity(TypedModule[Transform]):
   ...     def forward(self, x):
   ...         return dspy.Prediction(y=x)

   >>> with warnings.catch_warnings():
   ...     warnings.simplefilter("error", LegacyAPIWarning)
   ...     result = resolve_program(
   ...         Identity(),
   ...         registry=make_registry(),
   ...         params={"root": "double"},
   ...     )

   >>> result(x=4).y
   8

``LegacyAPIWarning`` subclasses Python's ``DeprecationWarning``. Standard Python
warning filters therefore apply. Enable them during migration, and promote this
specific category to errors in application tests once migrated. The project CI
runs canonical examples with legacy warnings treated as errors; compatibility
tests explicitly assert the expected warnings instead of globally ignoring them.

.. code-block:: console

   uv run python -m pytest -W error::dspy_structure.errors.LegacyAPIWarning

   uv run python scripts/check_canonical_examples.py

Error and session compatibility
-------------------------------

``StaticInferenceError`` remains an explicit-import compatibility alias of
``ContractError`` and emits a warning when requested. It is omitted from the
canonical public export list and wildcard imports. Catching the old alias still
works during migration. Diagnostic class names now use ``ContractError``; code
that compared exception-name strings should migrate as well.

Compiler-owned sampler methods still delegate to their private implementations
after warning. Do not move application code onto those private methods. Native
Optuna ``sample_independent`` and ``reseed_rng`` hooks, sampler configuration,
middleware enrichment and scoring protocols remain supported extension APIs.

Deprecation warnings alone do not change categorical choices. The subsequent
occurrence-configuration API uses schema-5 study identity, including private
configuration digests, and rejects older identities explicitly. Keep source contracts, policies, portfolios and evaluation
conditions compatible when replaying. Native DSPy full-program saving remains
the deployment format.
