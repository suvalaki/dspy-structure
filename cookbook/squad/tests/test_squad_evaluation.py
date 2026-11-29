"""SQuAD-specific secondary metrics use native shared evaluation offline."""

from types import SimpleNamespace

import dspy

from dspy_structure_cookbook import run


def test_squad_evaluation_records_secondary_exact_match_separately_from_token_f1():
    from dspy_structure_cookbook.data import metric_for

    class Answer(dspy.Module):
        def forward(self, context, question):
            return dspy.Prediction(answer="red blue blue" if question == "partial" else "The NEW York!")

    rows = [
        dspy.Example(
            context="fixture", question=question, answer=gold, gold_answers=[gold], example_id=question
        ).with_inputs("context", "question")
        for question, gold in (("partial", "red blue"), ("exact", "New York"))
    ]
    from dspy_structure_cookbook_squad.data import exact_match

    recipe = SimpleNamespace(name="squad", metric=metric_for("squad"), extra_metrics={"exact_match": exact_match})
    measured = run.evaluate(Answer(), rows, recipe, SimpleNamespace(history=[]), run.CallCounter())
    assert measured["quality_percent"] == 90.0
    assert measured["exact_match_percent"] == 50.0
    assert [row["exact_match"] for row in measured["rows"]] == [0.0, 1.0]


def test_squad_failed_prediction_receives_no_empty_normalization_exact_match_credit():
    from dspy_structure_cookbook.data import metric_for

    class Failure(dspy.Module):
        def forward(self, context, question):
            raise RuntimeError("Fixture task failure")

    row = dspy.Example(
        context="Fixture passage", question="Question?", answer="the", gold_answers=["the"], example_id="failed"
    ).with_inputs("context", "question")
    from dspy_structure_cookbook_squad.data import exact_match

    recipe = SimpleNamespace(name="squad", metric=metric_for("squad"), extra_metrics={"exact_match": exact_match})
    measured = run.evaluate(Failure(), [row], recipe, SimpleNamespace(history=[]), run.CallCounter())
    assert measured["quality_percent"] == measured["exact_match_percent"] == 0.0
    assert measured["prediction_failures"] == 1
    assert measured["rows"][0]["prediction"] is None
    assert measured["rows"][0]["exact_match"] == 0.0
