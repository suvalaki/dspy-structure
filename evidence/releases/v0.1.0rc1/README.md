# 0.1.0rc1 validation

The release retains the existing implementation and historical experiments.
Only distribution versions/internal pins, the lock and release documentation
change. No datasets, model weights or live provider calls are needed for release
validation. Repository visibility stays private.

Both supported interpreters run the existing complete offline suite, coverage
threshold checks, strict HTML builds and documentation tests. Reports in this
directory record their actual results. `release-validation.json` summarizes
these results, all sixteen distribution hashes and the clean-install smoke test.

The release wheels were installed into a fresh environment using normal package
metadata, without editable installs or uv workspace overrides:

```powershell
uv venv .pre-commit-cache/rc1-install --python .venv/Scripts/python.exe

uv pip install `
    --python .pre-commit-cache/rc1-install/Scripts/python.exe `
    --no-sources `
    --find-links dist/v0.1.0rc1 `
    "dspy-structure[cookbook]==0.1.0rc1"

uv pip check --python .pre-commit-cache/rc1-install/Scripts/python.exe
```

`wheel-install-smoke.json` records imports/versions, all five installed recipe
module and console commands, fifteen architecture replays and both decision dry
run entry points. The process changes into a temporary directory outside the
checkout and forbids socket connections and dotenv access. Its imports resolve
to installed `site-packages`.

Build each named project serially with `uv build --package NAME --out-dir
dist/v0.1.0rc1`. Each command builds its sdist first and then its wheel from that
archive. Initial concurrent building failed for six recipe wheels on Windows;
serial builds all succeeded without source changes. An independent archive
review verified versions, exact internal dependency pins, source bytes,
entry points and the absence of credential/cache payloads.

Reproduce the interpreter checks with each environment's Python:

```powershell
python -m coverage run -m pytest `
    -W error::dspy_structure.errors.LegacyAPIWarning `
    -q --junitxml=pytest.xml

python -m coverage json -o coverage.json

python scripts/check_coverage.py coverage.json

python -m sphinx -W --keep-going -b html docs docs/_build/html

python -m sphinx -W --keep-going -b doctest docs docs/_build/doctest

python scripts/check_docs.py

python scripts/check_canonical_examples.py

ruff check .

ruff format --check .

ty check

pre-commit run --all-files
```

The Python 3.13 test run additionally uses `-W error::ResourceWarning`. Coverage
data files are separate for concurrent interpreter runs. The existing expected
Optuna experimental group-sampler warning remains visible.
