# CI offline fixture correction — 2026-11-29

Remote inspection of `b3ca2f9635f95b2a841620e4cc7600cf8a4fcd5c` found:

- [Python docs run 46238000688](https://github.com/suvalaki/dspy-structure/actions/runs/46238000688): completed successfully.
- [Quality run 46238000748](https://github.com/suvalaki/dspy-structure/actions/runs/46238000748): Python 3.13 had two failures / 1,190 passes; matrix fail-fast cancelled Python 3.12. Package-local collection passed in both jobs before the failure.

Two decision-context tests patched `Recipe.load_splits` but passed the string
`"boolq"` to the legacy shared runner. That string path calls the generic loader
directly, bypassing the patch. Locally cached Hugging Face data masked the error;
the clean CI cache and HF offline guard exposed it. Native LM HTTP responses
remained mocked; this was a dataset-fixture leak, not a paid model invocation.

The tests now pass an explicit built recipe, so the existing synthetic selection,
held-out rows and provenance reach the driver. The runtime-test autouse fixture
also rejects any unmocked dataset loading, even if a local cache is populated.
Adding this guard before correcting the call reproduced both failures immediately
without invoking Hugging Face. After the call correction, all 140 decision tests
pass on Python 3.12.14 and 3.13.18: [3.12](decision-312.txt), [3.13](decision-313.txt).
Legacy warnings are errors in both runs; ResourceWarning is also an error on 3.13.

Only test isolation changes. No runtime/core/constructor code, coverage threshold,
exclusion, portfolio, historical source/report or experiment method changes.
No real dotenv values were read or credentials added. No live/paid model calls,
dataset downloads or manual deployment were performed. The focused fix is pushed
under the existing authorization, and its automatically triggered remote checks
are monitored separately; the local results above are not remote CI results.
