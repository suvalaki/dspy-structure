# Handoff: explicit structural construction

This repository is an implemented native DSPy/Optuna integration. The active
prerelease is 0.2.0rc3. Read AGENTS.md, ARCHITECTURE.md, SPEC.md, GOAL.md
and PLAN.md for current scope; IMPLEMENTATION_STATUS.md records actual validation.

Root signatures, declared structural child contracts and explicit constructor
adapters construct typed strategies before inference. Registry.dependency and
Build.shared add lazy named per-build resources through the same adapters, without
moving nested choices or adding categorical parameters. Application code owns
cleanup and ordinary serialization limitations. Applications use native Optuna objectives and DSPy
Evaluate. The 0.1 graph-replacement/configuration/compatibility APIs are removed.
CHANGELOG.md identifies the breaking changes. Historical evidence remains labeled
for its original implementation and is not fresh 0.2 measurement.

No commit, push, tag, publication, live model call, credential/dotenv read, dataset
download or environment upgrade is authorized by the replacement task. Complete
offline integration and the unchanged G14 quality gates before handoff. Report
true blockers without inventing success or performance advantages.
