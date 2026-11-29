"""Repository-wide historical artifacts are checked independently of package component tests."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from dspy_structure_cookbook import data
from dspy_structure_cookbook.catalog import TASK_NAMES, dataset_for

TASKS = {name: dataset_for(name) for name in TASK_NAMES}


def load(name, **kwargs):
    return data.load_splits(TASKS[name], **kwargs)


def fixture_rows(name, split, size=60):
    rows = []
    for index in range(size):
        if name == "sst2":
            row = {"sentence": f"Movie review {index}", "label": index % 2, "idx": index}
        elif name == "ag_news":
            row = {"text": f"News {split} {index}", "label": index % 4}
        elif name == "boolq":
            row = {"passage": f"Passage {index}", "question": f"Question {index}?", "answer": bool(index % 2)}
        elif name == "gsm8k":
            row = {"question": f"Math {split} {index}?", "answer": f"Reasoning not used as input. #### {index * 300:,}"}
        else:
            row = {
                "id": f"qa-{index}",
                "context": f"Shared passage {index // 3}",
                "question": f"Question {index}?",
                "answers": {"text": [f"Answer {index}", f"Alternative {index}"], "answer_start": [0, 1]},
            }
        rows.append(row)
    return rows


@pytest.fixture
def fake_loader(monkeypatch):
    datasets = {}
    calls = []
    for name, task in TASKS.items():
        for split in (task.selection_split, task.test_split):
            datasets[task.repository, split] = fixture_rows(name, split)

    def load(repository, **kwargs):
        calls.append((repository, kwargs))
        return datasets[repository, kwargs["split"]]

    monkeypatch.setattr(data, "_load_dataset", load)
    return datasets, calls


@pytest.mark.parametrize("name", TASK_NAMES)
def test_refactor_preserves_exact_historical_row_partition_and_provenance(name, fake_loader, monkeypatch):
    source = Path(__file__).resolve().parents[2] / "evidence/cookbook/source-snapshot/examples/cookbook/data.py"
    spec = importlib.util.spec_from_file_location("historical_cookbook_data", source)
    historical = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, historical)
    spec.loader.exec_module(historical)
    monkeypatch.setattr(historical, "_load_dataset", data._load_dataset)
    old_selection, old_test, old_provenance = historical.load_splits(name, selection_size=4, test_size=5, seed=19)
    selection, heldout, provenance = load(name, selection_size=4, test_size=5, seed=19)
    assert provenance == old_provenance
    assert [row.toDict() for row in selection + heldout] == [row.toDict() for row in old_selection + old_test]


def test_source_snapshot_and_historical_reports_keep_their_original_bytes():
    repository = Path(__file__).resolve().parents[2]
    archive = repository / "evidence/cookbook/source-snapshot"
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == len(manifest["historical_reports"]) == 10
    for record in manifest["sources"]:
        content = (archive / record["snapshot_path"]).read_bytes()
        assert len(content) == record["bytes"]
        assert hashlib.sha256(content).hexdigest() == record["sha256"]
    for record in manifest["historical_reports"]:
        assert hashlib.sha256((repository / record["path"]).read_bytes()).hexdigest() == record["sha256"]


def test_refactor_preservation_manifest_verifies_exact_pre_refactor_sources_and_historical_evidence():
    repository = Path(__file__).resolve().parents[2]
    manifest = json.loads((repository / "evidence/cookbook-refactor/preservation.json").read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 35
    assert len(manifest["historical_evidence"]) == 66
    for record in manifest["sources"] + manifest["historical_evidence"]:
        path = record.get("snapshot_path", record.get("path"))
        content = (repository / path).read_bytes()
        expected = {(record["bytes"], record["sha256"])}
        if "git_sha256" in record:
            expected.add((record["git_bytes"], record["git_sha256"]))
        assert (len(content), hashlib.sha256(content).hexdigest()) in expected, path
        if record.get("git_sha256", record["sha256"]) != record["sha256"]:
            # Text artifacts can be LF in a fresh clone while the original
            # Windows checkout retained CRLF. Accept only the two captured byte
            # fingerprints; protected historical source blobs remain exact.
            canonical = content.replace(b"\r\n", b"\n")
            assert (len(canonical), hashlib.sha256(canonical).hexdigest()) in expected, path
