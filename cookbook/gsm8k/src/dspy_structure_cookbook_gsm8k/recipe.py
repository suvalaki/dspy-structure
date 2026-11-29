"""GSM8K: direct answering, plan/solve, and draft/critic/correct alternatives."""

import dspy

from dspy_structure import ComponentRegistry, TypedModule, fixed, register
from dspy_structure_cookbook.common import Recipe
from dspy_structure_cookbook_gsm8k.data import DATASET, metric


class MathAnswer(dspy.Signature):
    """Solve the arithmetic word problem. Return only the final number, without units or explanation."""

    context: str = dspy.InputField(desc="Optional task context; may be empty.")
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Final numeric answer only.")


class MathPlan(dspy.Signature):
    """Plan the arithmetic in at most 40 words. Name quantities and operations; do not write code."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    notes: str = dspy.OutputField(desc="Concise arithmetic plan.")


class PlannedSolution(dspy.Signature):
    """Follow or repair the proposed arithmetic plan. Return only the final number, without units."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    notes: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Final numeric answer only.")


class MathDraft(dspy.Signature):
    """Give a tentative numeric answer and the key arithmetic in at most 35 words. Do not write code."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    draft: str = dspy.OutputField(desc="Short candidate solution, including its final number.")


class MathCritique(dspy.Signature):
    """Check the draft against the question. Note arithmetic or quantity errors in at most 35 words."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    draft: str = dspy.InputField()
    notes: str = dspy.OutputField(desc="Concise correction advice, or 'no error found'.")


class CorrectedSolution(dspy.Signature):
    """Solve the original problem using the draft and critique as fallible advice. Return only the final number."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    draft: str = dspy.InputField()
    notes: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Final numeric answer only, without units or explanation.")


def _native(signature, *, reasoning=False):
    """Keep native prompting strategies opaque to further structural replacement."""
    predictor = (
        dspy.ChainOfThought(
            signature,
            rationale_field=dspy.OutputField(desc="Brief arithmetic rationale, at most 25 words."),
            rationale_field_type=str,
        )
        if reasoning
        else dspy.Predict(signature)
    )
    return fixed(predictor, descend=False)


def build() -> Recipe:
    """Build an isolated portfolio without binding or calling any language model."""
    registry = ComponentRegistry()

    @register(id="direct", registry=registry)
    class Direct(TypedModule[MathAnswer]):
        def __init__(self):
            super().__init__()
            self.answer = _native(MathAnswer)

        def forward(self, context, question):
            return dspy.Prediction(answer=self.answer(context=context, question=question).answer)

    @register(id="decomposed", registry=registry)
    class PlanThenSolve(TypedModule[MathAnswer]):
        def __init__(self):
            super().__init__()
            self.plan = dspy.Predict(MathPlan)
            self.solve = dspy.Predict(PlannedSolution)

        def forward(self, context, question):
            notes = self.plan(context=context, question=question).notes
            answer = self.solve(context=context, question=question, notes=notes).answer
            return dspy.Prediction(answer=answer)

    @register(id="reviewed", registry=registry)
    class DraftCriticCorrect(TypedModule[MathAnswer]):
        def __init__(self):
            super().__init__()
            self.draft = dspy.Predict(MathDraft)
            self.critic = dspy.Predict(MathCritique)
            self.correct = dspy.Predict(CorrectedSolution)

        def forward(self, context, question):
            draft = self.draft(context=context, question=question).draft
            notes = self.critic(context=context, question=question, draft=draft).notes
            answer = self.correct(context=context, question=question, draft=draft, notes=notes).answer
            return dspy.Prediction(answer=answer)

    @register(id="plan-brief", registry=registry)
    class BriefPlan(TypedModule[MathPlan]):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathPlan)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    @register(id="plan-reasoned", registry=registry)
    class ReasonedPlan(BriefPlan):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathPlan, reasoning=True)

    @register(id="solve-direct", registry=registry)
    class DirectSolve(TypedModule[PlannedSolution]):
        def __init__(self):
            super().__init__()
            self.predict = _native(PlannedSolution)

        def forward(self, context, question, notes):
            return self.predict(context=context, question=question, notes=notes)

    @register(id="solve-reasoned", registry=registry)
    class ReasonedSolve(DirectSolve):
        def __init__(self):
            super().__init__()
            self.predict = _native(PlannedSolution, reasoning=True)

    @register(id="draft-direct", registry=registry)
    class DirectDraft(TypedModule[MathDraft]):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathDraft)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    @register(id="draft-reasoned", registry=registry)
    class ReasonedDraft(DirectDraft):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathDraft, reasoning=True)

    @register(id="critic-direct", registry=registry)
    class DirectCritic(TypedModule[MathCritique]):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathCritique)

        def forward(self, context, question, draft):
            return self.predict(context=context, question=question, draft=draft)

    @register(id="critic-reasoned", registry=registry)
    class ReasonedCritic(DirectCritic):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathCritique, reasoning=True)

    @register(id="correct-direct", registry=registry)
    class DirectCorrect(TypedModule[CorrectedSolution]):
        def __init__(self):
            super().__init__()
            self.predict = _native(CorrectedSolution)

        def forward(self, context, question, draft, notes):
            return self.predict(context=context, question=question, draft=draft, notes=notes)

    @register(id="correct-reasoned", registry=registry)
    class ReasonedCorrect(DirectCorrect):
        def __init__(self):
            super().__init__()
            self.predict = _native(CorrectedSolution, reasoning=True)

    references = {
        "direct": {"root": "direct"},
        "decomposed": {
            "root": "decomposed",
            "root::decomposed.a:plan": "plan-brief",
            "root::decomposed.a:solve": "solve-direct",
        },
        "reviewed": {
            "root": "reviewed",
            "root::reviewed.a:draft": "draft-direct",
            "root::reviewed.a:critic": "critic-direct",
            "root::reviewed.a:correct": "correct-direct",
        },
    }
    return Recipe(
        name="gsm8k",
        title="GSM8K arithmetic word problems",
        registry=registry,
        student=dspy.Predict(MathAnswer),
        metric=metric,
        dataset=DATASET,
        metric_name="numeric exact match",
        references=references,
        topology={
            "direct": "Direct -> fixed native Predict (1 call). Answer the original word problem.",
            "decomposed": "PlanThenSolve -> plan -> solve (2 calls). Choose direct or reasoned prompting for each stage.",
            "reviewed": (
                "DraftCriticCorrect -> draft -> critic -> correct (3 calls). "
                "Each stage independently chooses direct or reasoned native prompting. No generated code is executed."
            ),
        },
    )
