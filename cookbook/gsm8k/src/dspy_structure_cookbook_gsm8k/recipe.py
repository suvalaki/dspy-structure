"""GSM8K: direct answering, plan/solve, and draft/critic/correct alternatives."""

import dspy

from dspy_structure import Build, Registry, TypedModule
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
    """Construct a fixed native prompting implementation."""
    predictor = (
        dspy.ChainOfThought(
            signature,
            rationale_field=dspy.OutputField(desc="Brief arithmetic rationale, at most 25 words."),
            rationale_field_type=str,
        )
        if reasoning
        else dspy.Predict(signature)
    )
    return predictor


def build() -> Recipe:
    """Build an isolated portfolio without binding or calling any language model."""
    registry = Registry()

    class Direct(TypedModule[MathAnswer]):
        def __init__(self):
            super().__init__()
            self.answer = _native(MathAnswer)

        def forward(self, context, question):
            return dspy.Prediction(answer=self.answer(context=context, question=question).answer)

    class PlanThenSolve(TypedModule[MathAnswer]):
        def __init__(self, plan: TypedModule[MathPlan], solve: TypedModule[PlannedSolution]):
            super().__init__()
            self.plan = plan
            self.solve = solve

        def forward(self, context, question):
            notes = self.plan(context=context, question=question).notes
            answer = self.solve(context=context, question=question, notes=notes).answer
            return dspy.Prediction(answer=answer)

    class DraftCriticCorrect(TypedModule[MathAnswer]):
        def __init__(
            self,
            draft: TypedModule[MathDraft],
            critic: TypedModule[MathCritique],
            correct: TypedModule[CorrectedSolution],
        ):
            super().__init__()
            self.draft = draft
            self.critic = critic
            self.correct = correct

        def forward(self, context, question):
            draft = self.draft(context=context, question=question).draft
            notes = self.critic(context=context, question=question, draft=draft).notes
            answer = self.correct(context=context, question=question, draft=draft, notes=notes).answer
            return dspy.Prediction(answer=answer)

    class BriefPlan(TypedModule[MathPlan]):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathPlan)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    class ReasonedPlan(BriefPlan):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathPlan, reasoning=True)

    class DirectSolve(TypedModule[PlannedSolution]):
        def __init__(self):
            super().__init__()
            self.predict = _native(PlannedSolution)

        def forward(self, context, question, notes):
            return self.predict(context=context, question=question, notes=notes)

    class ReasonedSolve(DirectSolve):
        def __init__(self):
            super().__init__()
            self.predict = _native(PlannedSolution, reasoning=True)

    class DirectDraft(TypedModule[MathDraft]):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathDraft)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    class ReasonedDraft(DirectDraft):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathDraft, reasoning=True)

    class DirectCritic(TypedModule[MathCritique]):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathCritique)

        def forward(self, context, question, draft):
            return self.predict(context=context, question=question, draft=draft)

    class ReasonedCritic(DirectCritic):
        def __init__(self):
            super().__init__()
            self.predict = _native(MathCritique, reasoning=True)

    class DirectCorrect(TypedModule[CorrectedSolution]):
        def __init__(self):
            super().__init__()
            self.predict = _native(CorrectedSolution)

        def forward(self, context, question, draft, notes):
            return self.predict(context=context, question=question, draft=draft, notes=notes)

    class ReasonedCorrect(DirectCorrect):
        def __init__(self):
            super().__init__()
            self.predict = _native(CorrectedSolution, reasoning=True)

    registry.register(MathAnswer, Direct, id="direct", description=Direct.__doc__ or "")

    @registry.adapter("direct")
    def adapt_direct(build: Build) -> Direct:
        return Direct()

    registry.register(
        MathAnswer,
        PlanThenSolve,
        id="decomposed",
        description=PlanThenSolve.__doc__ or "",
        children={"plan": MathPlan, "solve": PlannedSolution},
    )

    @registry.adapter("decomposed")
    def adapt_decomposed(build: Build) -> PlanThenSolve:
        return PlanThenSolve(plan=build.child("plan"), solve=build.child("solve"))

    registry.register(
        MathAnswer,
        DraftCriticCorrect,
        id="reviewed",
        description=DraftCriticCorrect.__doc__ or "",
        children={"draft": MathDraft, "critic": MathCritique, "correct": CorrectedSolution},
    )

    @registry.adapter("reviewed")
    def adapt_reviewed(build: Build) -> DraftCriticCorrect:
        return DraftCriticCorrect(
            draft=build.child("draft"), critic=build.child("critic"), correct=build.child("correct")
        )

    registry.register(MathPlan, BriefPlan, id="plan-brief", description=BriefPlan.__doc__ or "")

    @registry.adapter("plan-brief")
    def adapt_plan_brief(build: Build) -> BriefPlan:
        return BriefPlan()

    registry.register(MathPlan, ReasonedPlan, id="plan-reasoned", description=ReasonedPlan.__doc__ or "")

    @registry.adapter("plan-reasoned")
    def adapt_plan_reasoned(build: Build) -> ReasonedPlan:
        return ReasonedPlan()

    registry.register(PlannedSolution, DirectSolve, id="solve-direct", description=DirectSolve.__doc__ or "")

    @registry.adapter("solve-direct")
    def adapt_solve_direct(build: Build) -> DirectSolve:
        return DirectSolve()

    registry.register(PlannedSolution, ReasonedSolve, id="solve-reasoned", description=ReasonedSolve.__doc__ or "")

    @registry.adapter("solve-reasoned")
    def adapt_solve_reasoned(build: Build) -> ReasonedSolve:
        return ReasonedSolve()

    registry.register(MathDraft, DirectDraft, id="draft-direct", description=DirectDraft.__doc__ or "")

    @registry.adapter("draft-direct")
    def adapt_draft_direct(build: Build) -> DirectDraft:
        return DirectDraft()

    registry.register(MathDraft, ReasonedDraft, id="draft-reasoned", description=ReasonedDraft.__doc__ or "")

    @registry.adapter("draft-reasoned")
    def adapt_draft_reasoned(build: Build) -> ReasonedDraft:
        return ReasonedDraft()

    registry.register(MathCritique, DirectCritic, id="critic-direct", description=DirectCritic.__doc__ or "")

    @registry.adapter("critic-direct")
    def adapt_critic_direct(build: Build) -> DirectCritic:
        return DirectCritic()

    registry.register(MathCritique, ReasonedCritic, id="critic-reasoned", description=ReasonedCritic.__doc__ or "")

    @registry.adapter("critic-reasoned")
    def adapt_critic_reasoned(build: Build) -> ReasonedCritic:
        return ReasonedCritic()

    registry.register(CorrectedSolution, DirectCorrect, id="correct-direct", description=DirectCorrect.__doc__ or "")

    @registry.adapter("correct-direct")
    def adapt_correct_direct(build: Build) -> DirectCorrect:
        return DirectCorrect()

    registry.register(
        CorrectedSolution, ReasonedCorrect, id="correct-reasoned", description=ReasonedCorrect.__doc__ or ""
    )

    @registry.adapter("correct-reasoned")
    def adapt_correct_reasoned(build: Build) -> ReasonedCorrect:
        return ReasonedCorrect()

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
        root_signature=MathAnswer,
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
