"""Native Optuna owns selection; native DSPy owns evaluation and persistence."""

import subprocess
import sys

import dspy
import optuna
import pytest

from dspy_structure import Build, Registry
from tests.test_registry_build import Constant, Pipeline, Task, populated_registry


@pytest.mark.parametrize("sampler_type", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_native_objective_evaluates_and_replays_a_known_winner(sampler_type):
    registry = Registry()
    registry.register(Task, Constant, id="wrong")
    registry.register(Task, Constant, id="right")
    registry.adapter("wrong")(lambda build: Constant(offset=0))
    registry.adapter("right")(lambda build: Constant(offset=2))
    rows = [dspy.Example(x=x, y=x + 2).with_inputs("x") for x in range(3)]
    evaluator = dspy.Evaluate(devset=rows, metric=lambda gold, pred: gold.y == pred.y, num_threads=2)
    study = optuna.create_study(direction="maximize", sampler=sampler_type(seed=6))
    study.enqueue_trial({"root": "wrong"})
    study.enqueue_trial({"root": "right"})

    def objective(trial):
        program = registry.build(Task, trial)
        evaluation = evaluator(program)
        trial.set_user_attr("observations", {"examples": len(evaluation.results)})
        return evaluation.score

    study.optimize(objective, n_trials=3)
    assert study.best_value == 100.0
    assert study.best_params == {"root": "right"}
    assert study.best_trial.user_attrs["observations"] == {"examples": 3}
    winner = registry.build(Task, optuna.trial.FixedTrial(study.best_params))
    assert type(winner) is Constant
    assert winner(x=8).y == 10
    assert not any(isinstance(value, (Registry, Build, optuna.Study)) for value in vars(winner).values())


def test_native_storage_keeps_the_construction_record_and_replay(tmp_path):
    storage_url = "sqlite:///" + (tmp_path / "study.db").as_posix().replace("{", "{{").replace("}", "}}")
    storage = optuna.storages.RDBStorage(storage_url)
    try:
        registry = populated_registry()
        study = optuna.create_study(storage=storage, study_name="builders", direction="maximize")
        study.enqueue_trial({"root": "pipeline"})
        study.optimize(lambda trial: float(registry.build(Task, trial, offset=3)(x=2).y), n_trials=1)
        loaded = optuna.load_study(storage=storage, study_name="builders")
        assert loaded.best_trial.user_attrs["construction"] == study.best_trial.user_attrs["construction"]
        replay = populated_registry().build(Task, optuna.trial.FixedTrial(loaded.best_params), offset=3)
        assert type(replay) is Pipeline
        assert replay(x=2).y == 11
    finally:
        storage.remove_session()
        storage.engine.dispose()


def test_native_full_program_save_load_executes_without_registry_or_sampler(tmp_path):
    registry = populated_registry()
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial({"root": "pipeline"})
    program = registry.build(Task, study.ask(), offset=3)
    destination = tmp_path / "program"
    program.save(destination, save_program=True)
    loaded = dspy.load(destination, allow_pickle=True)
    assert type(loaded) is Pipeline
    assert loaded(x=2).y == 11
    command = (
        "import dspy; "
        f"program=dspy.load({str(destination)!r}, allow_pickle=True); "
        "assert program(x=2).y==11; "
        "from dspy_structure import Build, Registry; "
        "assert not any(isinstance(value, (Registry, Build)) for value in vars(program).values()); "
        "print(type(program).__name__)"
    )
    result = subprocess.run([sys.executable, "-B", "-c", command], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Pipeline"


def test_constructed_predict_accepts_a_separate_native_prompt_optimizer():
    registry = Registry()
    registry.register(Task, dspy.Predict, id="predict")
    registry.adapter("predict")(lambda build: dspy.Predict(Task))
    program = registry.build(Task, optuna.trial.FixedTrial({"root": "predict"}))
    rows = [dspy.Example(x=1, y=2).with_inputs("x")]
    optimized = dspy.LabeledFewShot(k=1).compile(program, trainset=rows)
    assert optimized is not program
    assert optimized.demos[0].y == 2
    assert program.demos == []
