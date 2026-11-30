"""Attach evaluation references to native article traces without changing inputs."""

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import dspy
import mlflow
from dspy.utils.callback import ACTIVE_CALL_ID, BaseCallback
from mlflow.entities import AssessmentSource


@dataclass
class _Evaluation:
    program: dspy.Module
    examples: dict[tuple[str, str], deque[dspy.Example]]


class ReferenceAnswerCallback(BaseCallback):
    """Annotate only the evaluated program's article call, after native autolog.

    References stay outside predictor inputs. State contains only each active
    evaluation's devset and is discarded when evaluation ends, including errors.
    The runner evaluates sequentially; repeated inputs consume devset order.
    """

    def __init__(self):
        self._evaluations: dict[str, _Evaluation] = {}

    def on_evaluate_start(self, call_id: str, instance: dspy.Evaluate, inputs: dict[str, Any]) -> None:
        examples = defaultdict(deque)
        devset = inputs["devset"] if inputs.get("devset") is not None else instance.devset
        for example in devset:
            # This application evaluates AG News articles with exactly these two
            # input fields. Gold labels and IDs are evaluation-only fields.
            if set(example.inputs()) == {"context", "question"}:
                examples[example.context, example.question].append(example)
        self._evaluations[call_id] = _Evaluation(inputs["program"], dict(examples))

    def on_module_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        evaluation = self._evaluations.get(ACTIVE_CALL_ID.get())
        if evaluation is None or instance is not evaluation.program:
            return
        kwargs = inputs.get("kwargs", inputs)
        examples = evaluation.examples.get((kwargs.get("context"), kwargs.get("question")))
        span = mlflow.get_current_active_span()
        if not examples or span is None:
            return
        example = examples.popleft()
        metadata = {"example_id": example.example_id} if "example_id" in example else None
        mlflow.log_expectation(
            trace_id=span.trace_id,
            span_id=span.span_id,
            name="expected_answer",
            value=example.answer,
            source=AssessmentSource(source_type="CODE", source_id="dspy.Evaluate.devset"),
            metadata=metadata,
        )

    def on_evaluate_end(self, call_id: str, outputs: Any, exception: BaseException | None = None) -> None:
        self._evaluations.pop(call_id, None)
