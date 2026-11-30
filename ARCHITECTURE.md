# Declared structural choices and constructor adapters

Version 0.2.0rc3 adds named lazy shared dependencies to the rc2 constructor-adapter API, which replaced rc1 factory registration. The package selects pre-existing implementations, not generated source.

A Registry stores explicit implementation classes, their exact native Signature contracts, stable IDs/descriptions and fixed ordered mappings of direct named dependency contracts. Registration executes no constructor. Canonical IDs default to implementation.__module__ + "." + implementation.__qualname__; explicit IDs override that default. Adapter declarations can name classes or IDs. A class reference resolves immediately to its unique actual registered ID, never auto-enrolling anything. Later registrations do not retarget already normalised references; subsequent references to a multiply registered class are ambiguous.

Each selected implementation has an explicit constructor adapter. An adapter pattern constrains only direct dependencies: omitted slots or the exact declared Signature mean a contract fallback; registered implementation types/IDs mean exact selections. Patterns normalise to canonical IDs and contract wildcards. Dominance is componentwise: an exact constraint is more specific than a wildcard only when no other slot is less specific. A unique maximal matching adapter wins. Incomparable maxima and duplicate normalised patterns are explicit errors; count/order never break ties.

Registry.build starts from a root Signature and native Trial/FixedTrial. Native suggest_categorical chooses the root, then all of its direct children in declaration order. The parent adapter is resolved from those identities, then child selections/dispatch recurse in declaration order. All active selections and adapter resolutions complete before any application adapter or registered constructor executes. Bounded ephemeral private selected-call records defer construction; they are not a public/persistent IR and do not execute inference.

Materialisation invokes the resolved root adapter with explicit root inputs. Build.child(name, **kwargs) invokes an already-selected child adapter with parent-derived inputs. It never reselects, samples or infers a dependency. Thus one parent specialisation can call an amount-based child adapter, while another calls a step/limit adapter for the same execution contract. Each leaf adapter binds its heterogeneous class constructor through ordinary Python. Parent adapter variants share the parent's external input interface; child adapter interfaces may differ completely. No automatic forwarding/filtering or recovery exists.

Unknown child names, repeated requests and unconsumed declared children fail. A failed child attempt cannot be retried under another adapter or silently counted as successful consumption. Successful request consumption does not prove a parent actually uses the result; that remains application wiring, without graph inspection. Explicit aliases reuse a built module. Adapter contexts expire on return/errors. Constructor exceptions propagate and never select a fallback.

Selected results must have exactly the registered implementation class, plus the exact nominal TypedModule/native Predict execution contract. This prevents an adapter silently substituting a different strategy while recording the original ID. These are declaration/interface checks, not semantic correctness proofs. Component and adapter enrollment freeze consistently on first build; adapters remain trusted application code responsible for fresh equivalent initialization and external resources.

Registry.dependency declares a class and canonical logical-instance ID, sharing one collision-checked namespace with components. It has no execution signature or categorical domain. The same adapter decorator enrolls its provider, with no structural child pattern. Build.shared resolves an exact dependency ID or unique dependency type and constructs it only on demand. Multiple names of the same class have independent cache entries. Provider results use ordinary isinstance validation, allowing subclasses. Provider settings are explicit closures/defaults, not caller kwargs or inferred parent state.

Every Registry.build creates fresh private construction state shared by its module/provider frames: a value cache, failure cache and in-progress ID path. Providers may request other shared dependencies. Cycles fail with their path; involved keys remain failed even if a provider catches the cycle. Other provider/binding/type/missing-adapter failures are retained and rethrown without retry. No state crosses trials, replay, nested or independent concurrent builds. Providers get their own expiring Build frame and cannot request structural children. This is construction-time sharing, not ancestor provisioning, a runtime service locator or a new search engine. Structural choices remain nested and all structural selection/dispatch still finishes first.

Resources/configuration are not added to native params, semantic labels or trial metadata. Application modules hold only explicitly injected object references; the package attaches no cache/Build/Registry. Application code must own resource lifetime, including failed-build cleanup, for example through an ExitStack captured by providers. Construction does not close returned resources or make them serializable. Native whole-program persistence retains ordinary resource/class limitations.

The semantic bridge remains a small native Optuna sampler using native DSPy Choice evidence. Before each preselected choice, the registry publishes the actual contract/candidate IDs/descriptions through native trial attributes. The sampler receives available earlier same-trial choices and bounded completed history, plus an explicit JSON context callback. It requires a separate DSPy BaseLM declaring supports_decision_requests exactly True, validates native probability evidence and makes a standard weighted draw. DSPy's native decision translation supplies System One requests; the sampler does not install a chat adapter or accept chat-elicited numbers. Ordinary chat clients fail at sampler construction before any request. Random/TPE operate on the identical choices/IDs. Construction arguments are not automatically disclosed.

Applications write native study.optimize objectives and dspy.Evaluate calls. Native trial/time limits are boundary checks, not hard cancellation or money caps. Native storage/callbacks/history remain the source of truth. FixedTrial replays structure without selection-model/metric calls, with unchanged declarations/adapters/inputs; actual evaluation-mutated winners must be retained/saved. Returned modules run native DSPy/Python without registry/study/sampler routing. Native cloudpickle/import trust and TypedModule base dependencies remain.

Cookbook libraries own datasets, conversions, portfolios, typed settings and package-local tests; shared support owns generic native evaluation/provenance/reporting and its existing application lifecycle. Historical rc1/0.1 reports remain historical. Flex+GEPA is a distinct source/evolution alternative, not this implementation's target or a basis for performance-superiority claims.

The sampler-comparison cookbook composes this core without changing it. AG News
owns the fixed 39-configuration portfolio. Applications compare attempted trials
to a predeclared target and best-score progression, with failed/pruned attempts
counted and heldout assessment of the actual evaluated winner kept separate.
Native studies/trials and a completion callback own the lifecycle; no custom
clocks, sampler timing subclass, latency/usage accumulator or deadline metric is
present. Native DSPy/MLflow traces supply call durations when enabled.

The existing runner exposes six typed callbacks with detached public conditions
and result snapshots: run start/end, trial start/end, and assessment start/end.
Starts run in registration order; ends unwind in reverse so outer logging scopes
remain active for additional callbacks. Native Study/Trial arguments retain
normal trusted callback behavior. Callback errors fail the run and checkpoint;
all run-end hooks get a cleanup opportunity. No dispatcher, execution engine,
policy discovery or logging framework is added.

MLflow setup and native DSPy autologging are normal runner configuration. One
callback records sampler/seed parent runs, trial children with exact choices and
scores, and separate assessment children; traces are associated with those run
scopes. Colon-bearing Optuna keys are preserved in a JSON choices parameter and
artifacts, not silently renamed for MLflow's Windows parameter-key restriction.
The client is a package extra and the server an optional Compose profile. The
compatible cachetools pin is changed directly in the shared lockfile. Inspection
never initializes tracking/data/providers. Historical timing reports retain their
original schemas; the new typed report API has no timing compatibility layer.
