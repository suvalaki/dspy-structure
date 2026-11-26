"""Executable compatibility facts for the pinned native DSPy module API."""

import threading

import dspy
import pytest


class NativeContainer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predictor = dspy.Predict("text -> answer")
        self.predictor.demos = [dspy.Example(text="x", answer="y")]
        self.predictor._compiled = True
        self.alias = self.predictor
        self.parts = [self.predictor, {"key": (self.predictor,)}]

    def forward(self, text):
        return dspy.Prediction(answer=text)


def test_native_copy_preserves_aliases_containers_and_optimized_state():
    original = NativeContainer()
    copied = original.deepcopy()
    assert copied is not original
    assert copied.predictor is copied.alias is copied.parts[0] is copied.parts[1]["key"][0]
    assert copied.predictor is not original.predictor
    assert copied.predictor._compiled
    assert copied.predictor.demos[0].answer == "y"
    copied.predictor.demos.append(dspy.Example(text="z", answer="a"))
    assert len(original.predictor.demos) == 1
    # Native discovery deliberately returns just the first incoming reference.
    assert [name for name, _ in copied.named_sub_modules(type_=dspy.Predict)] == ["self.predictor"]


def test_native_copy_fallback_is_not_isolation_safe():
    original = NativeContainer()
    original.lock = threading.Lock()
    copied = original.deepcopy()
    assert copied.lock is original.lock
    assert copied.predictor is not copied.alias


def test_native_full_program_save_load(tmp_path):
    original = NativeContainer()
    original.save(tmp_path / "program", save_program=True)
    loaded = dspy.load(tmp_path / "program", allow_pickle=True)
    assert loaded(text="hello").answer == "hello"
    assert loaded.predictor is loaded.alias
    assert loaded.predictor.demos[0].answer == "y"


def test_native_invalid_trusted_loading(tmp_path):
    NativeContainer().save(tmp_path / "program", save_program=True)
    with pytest.raises(ValueError, match="allow_pickle"):
        dspy.load(tmp_path / "program")
