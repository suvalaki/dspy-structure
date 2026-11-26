"""Resume compatibility uses canonical portfolios and validates restrictions."""

import dspy
import optuna
import pytest

from dspy_structure import ComponentRegistry, ModuleChoice, StructuralOptimizer


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class OtherContract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Identity(dspy.Module):
    def forward(self, x):
        return dspy.Prediction(y=x)


def metric(example, prediction):
    return example.y == prediction.y


@pytest.mark.parametrize("original,changed", [(["a", "b"], ["b", "a"]), (None, ["b", "a"])])
def test_resume_accepts_equivalent_canonical_portfolios(original, changed):
    registry = ComponentRegistry()
    registry.register(Contract, Identity, id="a")
    registry.register(Contract, Identity, id="b")
    data = [dspy.Example(x=1, y=1).with_inputs("x")]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
    first = StructuralOptimizer(registry=registry, metric=metric, study=study, max_full_evals=1)
    first.compile(ModuleChoice(Contract, candidates=original), trainset=data)
    second = StructuralOptimizer(registry=registry, metric=metric, study=study, max_full_evals=1)
    assert second.compile(ModuleChoice(Contract, candidates=changed), trainset=data)(x=2).y == 2
    assert len(study.trials) == 2


@pytest.mark.parametrize("candidates,error", [(["unknown"], KeyError), (["other"], ValueError), (None, ValueError)])
def test_identity_does_not_normalize_invalid_portfolio(candidates, error):
    registry = ComponentRegistry()
    registry.register(OtherContract, Identity, id="other")
    optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=1)
    data = [dspy.Example(x=1, y=1).with_inputs("x")]
    with pytest.raises(error):
        optimizer.compile(ModuleChoice(Contract, candidates=candidates), trainset=data)
    assert optimizer.study.trials == []
