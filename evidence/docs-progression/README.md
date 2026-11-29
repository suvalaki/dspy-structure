# Constructor/dependency learning route — 2026-11-29

Documentation-only follow-up to 0.2.0rc3. The existing implementation, five lesson
sources, tests, metadata/lock and governing contracts are unchanged. No prerelease
bump or package churn was required. Earlier rc3/core evidence remains an accurate
checkpoint under evidence/dependencies rather than being rewritten.

The route now introduces one responsibility at a time:

1. Quickstart: no-argument leaf, runtime Signature, registration and leaf adapter.
2. Construction: explicit constants/closures/root kwargs, then selected child
   injection, parent-derived inputs, then heterogeneous fallback/exact adapters.
3. Dependencies: lazy requests at nested consumers, separate named instances,
   per-build identity and application-owned lifetime/failed cleanup.
4. Native search/persistence: objective/bounds, actual winner, replay and saving.
   The semantic sampler is optional afterward; complete cookbook apps are separate.

README, landing navigation and EXAMPLES point to that order. Detailed matching,
ambiguity/failure and resource boundaries live in the API reference. Focused
literal excerpts replace full registry dumps. Direct source-download links reach
all five actual lessons; no overlapping workflow/composition page or wrapper was
added. The native objective has one primary home and persistence links to it.

## Actual checks

- Both Python 3.12.14 and 3.13.18: fresh strict HTML over 26 source pages,
  **20 passing executable doctest blocks**, zero warnings/failures.
- Both: five canonical fresh-process offline lessons; API checker verifies all
  four exports and 23 supported parameters. README's leaf snippet executes in
  an isolated process outside checkout with network/dotenv blocked.
- Both generated sites: 32 HTML pages, **1,402 local links/anchors** checked and
  zero broken targets; all five downloaded lesson files match actual source.
  No external network link checker was run.
- Ruff lint/format (132 files) and configured ty pass. Eight applicable hook
  results are retained separately; the real index remains unchanged.
- All 121 protected code/metadata/governing file hashes match the pre-edit
  baseline. No source/example functional change invalidates the preceding
  640-test/G14/artifact measurements, so that campaign was not repeated.
- Independent readability/technical review found no actionable issues. It
  confirmed the constructor/runtime distinction, nested ownership, matching,
  identity/lifetime boundaries and baseline hashes; its selected navigation
  check covered 327 local links per build. The broader link audit above covers
  every generated HTML page.

The initial strict build caught two short RST heading underlines; those were
corrected and fresh final builds pass. Retained logs are final successful runs.
Generated raw outputs remain ignored; retained text trims trailing whitespace
only. No credentials/dotenv reads, live model/database calls, provider spending,
dataset downloads or dependency upgrades occurred.

## Commands

For each interpreter (.venv and .venv-313), the checks were:

```powershell
.venv/Scripts/python.exe -B scripts/check_docs.py
.venv/Scripts/python.exe -B scripts/check_canonical_examples.py
.venv/Scripts/python.exe -B -m sphinx -W --keep-going -E -b html -d build/docs-progression312/html-trees docs build/docs-progression312/html
.venv/Scripts/python.exe -B -m sphinx -W --keep-going -E -b doctest -d build/docs-progression312/doctest-trees docs build/docs-progression312/doctest
.venv-313/Scripts/python.exe -B scripts/check_docs.py
.venv-313/Scripts/python.exe -B scripts/check_canonical_examples.py
.venv-313/Scripts/python.exe -B -m sphinx -W --keep-going -E -b html -d build/docs-progression313/html-trees docs build/docs-progression313/html
.venv-313/Scripts/python.exe -B -m sphinx -W --keep-going -E -b doctest -d build/docs-progression313/doctest-trees docs build/docs-progression313/doctest
.venv/Scripts/ruff.exe check .
.venv/Scripts/ruff.exe format --check .
.venv/Scripts/ty.exe check
```

The local artifact audit uses HTMLParser/urlsplit to check relative targets stay
inside the generated site, exist and have their referenced anchors. It verifies
downloaded lesson bytes against examples/. README validation extracts its trusted
Python block and executes it under each interpreter with isolated imports and
network/dotenv guards. JSON results and baseline hashes are retained here.

No commit, push, tag or publication occurred. Final Git state is recorded in
git-state.json after closing the evidence; prior authorized work is preserved.
