"""SQuAD: direct spans, support/extraction, and draft/verify/refine alternatives."""

import dspy

from dspy_structure import ComponentRegistry, TypedModule, fixed, register
from dspy_structure_cookbook.common import Recipe
from dspy_structure_cookbook_squad.data import DATASET, exact_match, metric


class ReadingAnswer(dspy.Signature):
    """Answer the question using only the passage. Return the shortest exact answer span, without explanation."""

    context: str = dspy.InputField(desc="The source passage containing the answer.")
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="A short verbatim span from the passage.")


class SupportSelection(dspy.Signature):
    """Copy the shortest passage excerpt that supports answering the question. Do not invent or paraphrase facts."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    evidence: str = dspy.OutputField(desc="Relevant verbatim excerpt, preferably one sentence.")


class SupportedExtraction(dspy.Signature):
    """Extract the shortest exact answer span. Use the supporting excerpt, checking it against the full passage."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    evidence: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="A short verbatim span from the original passage, without explanation.")


class ReadingDraft(dspy.Signature):
    """Propose the shortest exact passage span answering the question. Return only that candidate span."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    draft: str = dspy.OutputField(desc="Tentative verbatim answer span.")


class AnswerVerification(dspy.Signature):
    """Check whether the draft answers the question and occurs in the passage. Give correction advice in at most 35 words."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    draft: str = dspy.InputField()
    notes: str = dspy.OutputField(desc="Concise verification, citing the relevant passage words.")


class RefinedAnswer(dspy.Signature):
    """Use the passage to verify or replace the draft. Return only the shortest correct verbatim answer span."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    draft: str = dspy.InputField()
    notes: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Final short answer copied exactly from the passage.")


def _native(signature, *, reasoning=False):
    """Keep native prompting strategies opaque to further structural replacement."""
    predictor = (
        dspy.ChainOfThought(
            signature,
            rationale_field=dspy.OutputField(desc="Brief passage-grounded rationale, at most 25 words."),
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
    class Direct(TypedModule[ReadingAnswer]):
        def __init__(self):
            super().__init__()
            self.answer = _native(ReadingAnswer)

        def forward(self, context, question):
            return dspy.Prediction(answer=self.answer(context=context, question=question).answer)

    @register(id="decomposed", registry=registry)
    class SupportThenExtract(TypedModule[ReadingAnswer]):
        def __init__(self):
            super().__init__()
            self.support = dspy.Predict(SupportSelection)
            self.extract = dspy.Predict(SupportedExtraction)

        def forward(self, context, question):
            evidence = self.support(context=context, question=question).evidence
            answer = self.extract(context=context, question=question, evidence=evidence).answer
            return dspy.Prediction(answer=answer)

    @register(id="reviewed", registry=registry)
    class DraftVerifyRefine(TypedModule[ReadingAnswer]):
        def __init__(self):
            super().__init__()
            self.draft = dspy.Predict(ReadingDraft)
            self.verify = dspy.Predict(AnswerVerification)
            self.refine = dspy.Predict(RefinedAnswer)

        def forward(self, context, question):
            draft = self.draft(context=context, question=question).draft
            notes = self.verify(context=context, question=question, draft=draft).notes
            answer = self.refine(context=context, question=question, draft=draft, notes=notes).answer
            return dspy.Prediction(answer=answer)

    @register(id="support-direct", registry=registry)
    class DirectSupport(TypedModule[SupportSelection]):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportSelection)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    @register(id="support-reasoned", registry=registry)
    class ReasonedSupport(DirectSupport):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportSelection, reasoning=True)

    @register(id="extract-direct", registry=registry)
    class DirectExtraction(TypedModule[SupportedExtraction]):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportedExtraction)

        def forward(self, context, question, evidence):
            return self.predict(context=context, question=question, evidence=evidence)

    @register(id="extract-reasoned", registry=registry)
    class ReasonedExtraction(DirectExtraction):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportedExtraction, reasoning=True)

    @register(id="draft-direct", registry=registry)
    class DirectDraft(TypedModule[ReadingDraft]):
        def __init__(self):
            super().__init__()
            self.predict = _native(ReadingDraft)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    @register(id="draft-reasoned", registry=registry)
    class ReasonedDraft(DirectDraft):
        def __init__(self):
            super().__init__()
            self.predict = _native(ReadingDraft, reasoning=True)

    @register(id="verify-direct", registry=registry)
    class DirectVerification(TypedModule[AnswerVerification]):
        def __init__(self):
            super().__init__()
            self.predict = _native(AnswerVerification)

        def forward(self, context, question, draft):
            return self.predict(context=context, question=question, draft=draft)

    @register(id="verify-reasoned", registry=registry)
    class ReasonedVerification(DirectVerification):
        def __init__(self):
            super().__init__()
            self.predict = _native(AnswerVerification, reasoning=True)

    @register(id="refine-direct", registry=registry)
    class DirectRefinement(TypedModule[RefinedAnswer]):
        def __init__(self):
            super().__init__()
            self.predict = _native(RefinedAnswer)

        def forward(self, context, question, draft, notes):
            return self.predict(context=context, question=question, draft=draft, notes=notes)

    @register(id="refine-reasoned", registry=registry)
    class ReasonedRefinement(DirectRefinement):
        def __init__(self):
            super().__init__()
            self.predict = _native(RefinedAnswer, reasoning=True)

    references = {
        "direct": {"root": "direct"},
        "decomposed": {
            "root": "decomposed",
            "root::decomposed.a:support": "support-direct",
            "root::decomposed.a:extract": "extract-direct",
        },
        "reviewed": {
            "root": "reviewed",
            "root::reviewed.a:draft": "draft-direct",
            "root::reviewed.a:verify": "verify-direct",
            "root::reviewed.a:refine": "refine-direct",
        },
    }
    return Recipe(
        name="squad",
        title="SQuAD passage-grounded question answering",
        registry=registry,
        student=dspy.Predict(ReadingAnswer),
        metric=metric,
        dataset=DATASET,
        extra_metrics={"exact_match": exact_match},
        metric_name="token F1",
        references=references,
        topology={
            "direct": "Direct -> fixed native Predict (1 call). Copy a concise answer span from the passage.",
            "decomposed": (
                "SupportThenExtract -> support -> extract (2 calls). "
                "Select evidence before extracting a span; independently choose direct or reasoned prompting."
            ),
            "reviewed": (
                "DraftVerifyRefine -> draft -> verify -> refine (3 calls). "
                "Verify support against the passage before producing the final span; each child has two strategies."
            ),
        },
    )
