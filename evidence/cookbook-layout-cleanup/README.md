# Cookbook layout cleanup — 2026-11-29

The initial baseline was committed and pushed first:
`ce305d01c2bd3082376b5d97ef7f680a656d411d`, verified at `origin/main` with a clean
working tree. This focused follow-up removes the ten current
`examples/cookbook/*.py` forwarding files. Ordinary API lessons remain under
`examples/`; real task applications use the independent `cookbook/` packages.
No core/runtime or constructor-configuration behavior changes, and the synthetic
root benchmark stays in place.

README and current cookbook guides now use canonical package imports/commands.
The removal note is explicit. Historical explanatory text, reports, manifests
and `evidence/cookbook/source-snapshot/examples/cookbook` remain unchanged.

Verified the actual native Pydantic summarizer with
`python -m dspy_structure_cookbook.summarize --help` before updating the guide.
Then executed it against the retained reports with socket/URL/dotenv access
blocked and output under ignored build storage. It regenerated 10 comparison
rows and 40 strategy rows without inference or historical input changes:
[result](summary-check.json). The documented output now uses a separate
`evidence/cookbook-summary` directory instead of the historical evidence root.

Strict HTML and all 362 documentation tests pass for these edits. The concurrent
package-test migration is integrated in the same follow-up commit after its
tested-ready handoff: all seven package-local suites, 1,192 aggregate tests on
both supported interpreters, unchanged 98.9145% statement / 96.6011% branch
coverage and all quality gates pass. See
[test ownership evidence](../cookbook-test-ownership/README.md).

An independent read-only follow-up audit reviewed 85 candidate text files,
including 34 Python ASTs and four JSON artifacts, plus 20 authorized deletions.
It found no real credentials or unmocked provider invocations. The new shared
test helper installs its native HTTP mock before constructing the LM and uses
an inert fixture credential. Real dotenv contents were not read. The final
staged blobs and added validation logs are rescanned before commit/push.
The final combined staged set also passes all eight applicable hooks:
[transcript](pre-commit-final.txt). The staged credential/offline audit is
recorded separately in [safeguards.json](safeguards.json).

All historical source/report hashes are retained. Only curated source, test,
configuration, documentation and validation evidence is included; environments,
caches, built archives, raw coverage databases and regenerated summary tables
remain ignored. No live/paid calls or manual deployment are part of this work.
