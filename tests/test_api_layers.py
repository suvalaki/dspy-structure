"""Public fixed-predictor programs retain native downstream DSPy behavior."""

import dspy
from dspy.utils.dummies import DummyLM

from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule, fixed, register, resolve_program


class Answer(dspy.Signature):
    text: str = dspy.InputField()
    answer: str = dspy.OutputField()


def test_fixed_predictor_wrapper_accepts_native_prompt_optimization_and_saving(tmp_path):
    registry = ComponentRegistry()

    @register(id="direct", registry=registry)
    class Direct(TypedModule[Answer]):
        def __init__(self):
            super().__init__()
            self.predict = fixed(dspy.Predict(Answer))

        def forward(self, text):
            return self.predict(text=text)

    examples = [dspy.Example(text="sample", answer="yes").with_inputs("text")]

    def agreement(example, prediction, trace=None):
        return float(example.answer == prediction.answer)

    optimizer = StructuralOptimizer(registry=registry, metric=agreement, max_full_evals=1, num_threads=1)
    source = Direct()
    with dspy.context(lm=DummyLM({"sample": {"answer": "yes"}})):
        winner = optimizer.compile(source, valset=examples)
        assert optimizer.study.best_params == {"root": "direct"}
        assert winner.predict.demos == []
        tuned = dspy.BootstrapFewShot(
            metric=agreement,
            max_bootstrapped_demos=1,
            max_labeled_demos=0,
        ).compile(winner, trainset=examples)
        assert tuned._compiled
        assert len(tuned.predict.demos) == 1
        assert tuned(text="sample").answer == "yes"
    assert winner.predict.demos == source.predict.demos == []

    artifact = tmp_path / "fixed-native-program"
    tuned.save(artifact, save_program=True)
    loaded = dspy.load(artifact, allow_pickle=True)
    assert len(loaded.predict.demos) == 1
    rebuilt = resolve_program(source, params={"root": "direct"}, registry=registry)
    assert rebuilt.predict.demos == []
    assert optimizer.budget.used == 1
