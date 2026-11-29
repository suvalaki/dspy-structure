# Obsolete API/runtime audit — 2026-11-29

Result: **no obsolete structural runtime or compatibility path found**. No package,
consumer or test source changes were needed. This audit adds evidence/status only;
the eight-package version remains 0.2.0rc2.

## Core and executable rejection checks

Read all four core files and inspected the real register/adapter/build/child
signatures, records, normalization, dispatch, preselection and materialisation.
Candidate stores a class identity and fixed child contracts, not a builder,
factory, prototype or constructor overlay. There are no callable-registration
branches, positional child-Signature overloads, lazy legacy exports, warning
adapters, constructor metadata rewrites, automatic graph replacement, middleware
or custom scoring/search lifecycle. Native trial selection precedes adapters;
constructor errors propagate without retry.

The retained [executable probe](obsolete_api_probe.py) ran with isolated imports
from source on Python 3.12.14/3.13.18 and from the installed rc2 wheel on 3.12.14,
each outside the checkout with network and dotenv operations blocked. Every run
verified:

- Exactly four supported exports and three importable core submodules.
- Twenty-three removed top-level symbols absent, five removed registry-module
  symbols absent, and all fifteen removed modules nonimportable.
- Seven removed calls rejected with TypeError: function/lambda/partial factory
  registration, builder keyword registration, init_kwargs registration overlays,
  positional child Signature and positional child construction input.
- Rejected factories never execute or enroll components. Class registration has
  no constructor side effects; selected params are present before construction.
- Supported contract fallback and exact specialization still construct native
  programs. Missing adapters fail without implicit constructor/factory fallback.

Exact results/errors/import origins are in [post-audit-probes.json](post-audit-probes.json).

## Active consumers and independent review

Reviewed examples, root benchmark, cookbook source/local tests, native driver,
CLI/settings/reports, decision context, guides/doctests, API/example/install
scripts and CI. A separate read-only reviewer parsed 100 active Python files,
covering 124 registration calls, 121 adapter declarations and 53 child calls.
No obsolete factory registration or child call with a repeated Signature was
found. The reviewer reported no actionable remnants and made no edits.

Deliberately retained current facilities are not old structural adapters:

- examples/construction.py's make_fancy is an application-owned helper called
  inside an explicit adapter; it cannot be registered as an implementation.
- Cookbook shared data/catalog/runner conveniences accept finite recipe names,
  metrics and current application calls; they do not accept old structural
  factories/contracts or invoke graph replacement/overlays. Current local tests
  exercise them. ExperimentDriver.configure configures an experiment, not module
  constructor metadata.
- ExperimentDriver's native named_sub_modules call observes replay topology
  after construction. It does not discover or replace structural choices.
- Native DSPy composition/copy/evaluation/provider tests establish pinned upstream
  behavior. They do not retain the removed extension implementation.
- Historical rc1/0.1 release records, benchmark reports/source snapshots, earlier
  evidence and explicit migration removal notes preserve their accurate history.
  Negative public API assertions refer to removed names to verify absence.

No skipped/xfail compatibility branches or suppressed legacy warnings were found
in active Python tests. Labels containing builder in test data/study names do not
provide callable registration behavior.

## Packaged and installed contents

Reverified all eight existing rc2 wheel/sdist hashes against the original audit,
and compared all 47 runtime Python files byte-for-byte across current source,
sdists, wheels and installed packages. Core payload is exactly __init__.py,
registry.py, sampler.py and typed_module.py. No removed runtime module is shipped;
wheels contain no bytecode payload. Exact inventories are in
[post-audit-artifacts.json](post-audit-artifacts.json).

No rebuild was necessary because runtime source and artifact bytes are unchanged.
Installed checks reuse unchanged pinned third-party dependencies read-only;
this is not fresh dependency bootstrapping.

## Focused verification and commands

- The four core/native/semantic pytest files passed **130 tests on each supported
  interpreter**; Python 3.13 treated ResourceWarning as error. JUnit evidence is
  retained in post-audit-pytest-python312.xml and post-audit-pytest-python313.xml.
- Ruff lint passes; all 130 active Python files already match formatting.
- The retained probe independently passes Ruff lint/format.
- No runtime/test changes invalidate the preceding full 596-case-per-interpreter
  G14 measurements. The full suite/docs/build campaign was not repeated for an
  evidence-only audit. Thresholds, exclusions and dependencies are unchanged.

```powershell
.venv/Scripts/python.exe -I evidence/adapters/obsolete_api_probe.py src/dspy_structure
.venv-313/Scripts/python.exe -I evidence/adapters/obsolete_api_probe.py src/dspy_structure
build/adapters-install/Scripts/python.exe -I evidence/adapters/obsolete_api_probe.py build/adapters-install/Lib/site-packages
.venv/Scripts/python.exe -m pytest -q tests/test_public_api.py tests/test_registry_build.py tests/test_native_workflow.py tests/test_sampler.py --junitxml=build/obsolete-api-pytest312.xml
.venv-313/Scripts/python.exe -m pytest -q tests/test_public_api.py tests/test_registry_build.py tests/test_native_workflow.py tests/test_sampler.py -W error::ResourceWarning --junitxml=build/obsolete-api-pytest313.xml
.venv/Scripts/ruff.exe check .
.venv/Scripts/ruff.exe format --check .
.venv/Scripts/ruff.exe check evidence/adapters/obsolete_api_probe.py
.venv/Scripts/ruff.exe format --check evidence/adapters/obsolete_api_probe.py
```

The retained JSON probe runs used absolute script/expected-source paths and a
temporary working directory outside checkout. The commands above are equivalent
checkout-relative invocations. Archive verification read existing trusted
archives without extracting or executing them; it matched exact path inventories,
bytes and the retained SHA256 values.

Final Git remains main at 126e1dc4e7069167070e3b064ff957b8b17c5847, with empty
real index, 79 modified tracked paths, 71 tracked deletions and 12 untracked
entries. Prior authorized work and historical tracked evidence remain unchanged.
No reset, commit/push/tag/publication, live calls, dataset downloads, real dotenv
reads or dependency upgrades occurred.
