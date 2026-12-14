# Runnable lessons

The basic lessons are progressive API guides. Read the short stages first, then run or inspect their complete sources. Cookbook applications are separate and come after the learning route.

1. {doc}`quickstart`: a leaf with no constructor settings.
2. {doc}`guides/construction`: explicit constants/closures/root kwargs, injected child strategies, parent-derived inputs, then heterogeneous constructors and specialised adapters.
3. {doc}`guides/dependencies`: resources requested by nested consumers, named instances, per-build identity and application-owned cleanup.
4. {doc}`guides/search` and {doc}`guides/persistence`: a native objective/bounds, actual winner versus replay, and saving. {doc}`guides/semantic` is an optional decision-mechanism comparison afterward.
5. {doc}`guides/middleware`: prepare typed decision evidence and instructions using packaged core stages and one small callable.
6. {doc}`guides/decision_ensemble`: choose an ensemble sampler or native predictor that combines presentation orders with explicit permutation and aggregation strategies.

Run these seven commands from the repository root with the pinned environment; every command is offline. Several learning stages share one complete lesson rather than introducing more modules or overlapping guides.

| Runnable source | Command | What it demonstrates |
|---|---|---|
| {download}`basic.py <../examples/basic.py>` | `python -m examples.basic --budget 4` | No-argument leaves; the complete native objective retains its actual winner |
| {download}`construction.py <../examples/construction.py>` | `python -m examples.construction` | Before/After settings, child injection, fallback/exact dispatch and heterogeneous constructors |
| {download}`nested.py <../examples/nested.py>` | `python -m examples.nested --sampler tpe --budget 4` | Declared nested children, then eleven explicit complete architecture IDs replayed into those modules |
| {download}`dependencies.py <../examples/dependencies.py>` | `python -m examples.dependencies` | Nested Sql/Local choices, lazy sharing, named pools and caller-owned cleanup |
| {download}`semantic.py <../examples/semantic.py>` | `python -m examples.semantic` | Complete architecture choices with decision-only completed-choice exclusion and uniformly mocked native probabilities |
| {download}`decision_middleware.py <../examples/decision_middleware.py>` | `python -m examples.decision_middleware` | Typed core middleware, contract examples, recorded observations, implementation code and an application callable |
| {download}`decision_ensemble.py <../examples/decision_ensemble.py>` | `python -m examples.decision_ensemble` | Interchangeable ensemble sampler, native predictors, arithmetic/geometric pools and a position-sensitive offline response fixture |

`examples.offline_provider` contains the explicit HTTP-boundary fixture used by the decision lessons and synthetic benchmark. It declares native decision support, accepts only `/v1/systemone` requests, and reads no real credentials. Its uniform evidence ignores semantic content. It records the structured `state.inputs.evidence` and choice question so examples can inspect the actual native translation. It does not ask a chat model to generate probability numbers.

`python scripts/check_canonical_examples.py` runs these lessons in fresh processes. `python -m benchmarks.run --seeds 0 1 --budget 6 --output build/benchmark-complete-architectures.json` compares the same eleven complete architecture IDs under native and mocked controls. Random/TPE keep native repeated proposals; decision controls exclude completed IDs and stop at catalog coverage. The recorded protocol distinguishes this repeat-policy difference and preserves the original nested exhaustive reference. Existing output needs `--overwrite`; no historical evidence file is a default target.

Complete applications belong to the independent `dspy_structure_cookbook_<task>` libraries under `cookbook/`, such as the {download}`BoolQ recipe <../cookbook/boolq/src/dspy_structure_cookbook_boolq/recipe.py>`. There are no `examples/cookbook` forwarding wrappers. Their imports/help/default inspection are offline; dataset/model execution uses explicit `--run`. See {doc}`cookbook/index` for direct package commands, typed settings, models and historical reports.
