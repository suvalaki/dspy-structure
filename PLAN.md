# Current local MLflow UI backport

1. Snapshot the current backend/package identities and all experiment records/
   artifacts; retain a SQLite-safe local backup before replacing the container.
2. Build only the MLflow3.18 release frontend with exact upstream fix27909 source
   and tests. Pin build/runtime images and source/checksums; run upstream tests.
3. Recreate only the MLflow service with its unchanged named volume and settings.
   Compare backend/package hashes, logical database records and artifact bytes.
4. Verify existing stored task traces render as chat in the browser, keep native
   DSPy autologging/SDK unchanged, and record actual checks and limitations.

The user authorized this local UI deployment. No logging layer, model/benchmark
run, SDK/backend upgrade or new commit/push is included. Earlier plans follow.

# Runner lifecycle and trial-count amendment

1. Root: replace experiment timing machinery with native trial counts and six
   typed callback stages; preserve model isolation, winner identity, native error
   behavior and report checkpoints. Own native runner tests/helper/integration.
2. Trial-report owner: replace settings/reporting and owned tests; strict attempted
   counts, null nonhits/all-run denominators, winner/heldout results and no timing
   aliases. Add typed MLflow settings.
3. Campaign owner: migrate existing campaign runner/artifacts, implement one
   ordinary MLflow callback and native DSPy autolog setup; prove real local-store
   scores, exact choices, task/decision trace linkage, scope ordering and cleanup.
4. Guides owner: migrate active guides and add optional persistent MLflow Compose
   profile; preserve historical artifacts and verify docs/config without launching.
5. Root: requested MLflow dependency/compatible unconditional cachetools lock pin,
   governing docs/status, full G14 on both interpreters, package/installed checks,
   concise new evidence, and independent final review/fixes before handoff.

No new optimizer facade, event bus, timer framework, compatibility/deprecation
layer, live/provider/dataset/key/remote tracking call, image pull/start, commit,
push, tag or publication. Preserve preceding unrelated unstaged work. The earlier
plans below record completed prior amendments and are historical.

# Named lazy dependency extension plan

## Native-decision correction

1. Core coordinator: require native decision capability in DecisionSampler,
   remove its chat-adapter context, migrate root provider mocks to System One,
   and cover rejection before requests and native probability evidence.
2. Cookbook owner: separate typed task/chat and decision/System One settings and
   builders; migrate active recipe/comparison paths and offline wire tests.
3. Guides owner: update active examples/docs/checks, keep historical evidence
   intact, and explain that earlier chat-selector results are not native
   decision-model performance evidence.
4. Integrate full G14 Python 3.12/3.13, style/types/hooks, package-local discovery,
   docs/examples and affected source/wheel/installed checks. Record new evidence
   separately and complete independent review of the integrated result.

No live/service/catalog/dataset/price/credential requests, dependency upgrades,
version churn, staging, commit or push are authorized. Preserve all preceding
unstaged sampler-comparison work. This correction changes the sampler's accepted
model contract, without adding a compatibility or optional chat path.

## Current sampler-comparison cookbook amendment

1. Preserve clean committed base16f802e and core APIs. Verify pinned native
   callbacks/history/evaluation/Optuna timing through offline executable tests.
2. Task portfolio owner: AG News comparison.py and recipe-local tests; 39 fixed
   sound prompt/composition variants, preserving its existing basic recipe/data.
3. Settings/report owner: new application settings.py/reporting.py and local
   tests; validated safe inspection and honest all-run/null/failure summaries.
4. Native-run owner: experiment.py plus HTTP/time-boundary helpers/local tests;
   ordinary native objective/callback, setup/selection/usage/deadline/heldout.
5. Coordinator: campaign CLI/provenance/artifacts/tests, workspace/lock/quality,
   docs/governing status, integration and all required offline gate evidence.
6. Independent reviewer: fairness, timing/failure/overrun/heldout/report semantics
   and final source/quality/artifact reconciliation. Coordinator integrates fixes.

No live execution, third-party upgrades or commit/push for this amendment. Complete
the full affected offline gates without relaxing coverage or rewriting history.
Earlier sequencing below records the already completed rc3 core checkpoint.

The 2026-11-29 named-dependency amendment extends rc2 adapters without ancestor scopes or hoisting nested choices. Preserve existing unstaged work and historical evidence.

1. Read governing docs/status/release/style conventions; verify real revision/status and preserve prior work. Fix dependency/adapter/shared reference and cache semantics.
2. Add collision-checked named dependency declarations and providers through the existing adapter decorator. Add one build-local lazy value/failure/path cache, with type validation, useful cycle errors and expiring provider frames. Preserve complete nested structural preselection and all removed APIs.
3. In parallel, add focused root tests and the richly commented dependency lesson/docs. Existing cookbook portfolios/driver need no resource abstraction; verify they still execute unchanged native construction. Keep package-local ownership.
4. Advance all eight manifests/internal pins/lock to 0.2.0rc3. Update governing docs, API/quality discovery and release/ownership limits; preserve historical evidence and exact upstream style/coverage conventions.
5. Integrate full offline Python3.12/3.13 suites/branch coverage, docs/doctests/five lessons, cookbook-local collection, native semantic boundaries/replay/deployment, source/wheel/installed checks and benchmark mechanics. Retain concise evidence and dependency-bootstrap qualification without shared upgrades.
6. Complete independent final source/evidence review, fix concrete findings and rerun justified checks. Report actual API/version/results/ownership limits and exact uncommitted Git state. No staging/commit/push/tag/publication.

## Ownership boundaries

| Workstream | Owns |
|---|---|
| Coordinator | Core registry/selection/materialisation/sampler integration, governing docs/status/changelog, all metadata/lock/CI, artifact checks and final integration |
| Core validation | Root named dependency/cache/reference/lifecycle tests and failure paths, preserving existing adapter/native/semantic/historical checks |
| Cookbook migration | All cookbook sources and package-local tests, explicit class/adapters/dependencies, existing settings/endpoints/reporting |
| Guides migration | README, progressive dependency example, docs/releases/API/ownership limits, docs/example validation scripts |
| Independent review | Read-only final source/requirements/evidence review after integration; coordinator owns fixes |

No overlapping edits or blind merges. All agents share this checkout; no new user-owned chats or agent machinery in the package. Wait for all contributions and complete final independent review before handoff.
