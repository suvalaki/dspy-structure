"""SQuAD: direct spans, support/extraction, and draft/verify/refine alternatives."""

import dspy

from dspy_structure import Build, Registry, TypedModule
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
    """Construct a fixed native prompting implementation."""
    predictor = (
        dspy.ChainOfThought(
            signature,
            rationale_field=dspy.OutputField(desc="Brief passage-grounded rationale, at most 25 words."),
            rationale_field_type=str,
        )
        if reasoning
        else dspy.Predict(signature)
    )
    return predictor


def build() -> Recipe:
    """Build an isolated portfolio without binding or calling any language model."""
    registry = Registry()

    class Direct(TypedModule[ReadingAnswer]):
        def __init__(self):
            super().__init__()
            self.answer = _native(ReadingAnswer)

        def forward(self, context, question):
            return dspy.Prediction(answer=self.answer(context=context, question=question).answer)

    class SupportThenExtract(TypedModule[ReadingAnswer]):
        def __init__(self, support: TypedModule[SupportSelection], extract: TypedModule[SupportedExtraction]):
            super().__init__()
            self.support = support
            self.extract = extract

        def forward(self, context, question):
            evidence = self.support(context=context, question=question).evidence
            answer = self.extract(context=context, question=question, evidence=evidence).answer
            return dspy.Prediction(answer=answer)

    class DraftVerifyRefine(TypedModule[ReadingAnswer]):
        def __init__(
            self,
            draft: TypedModule[ReadingDraft],
            verify: TypedModule[AnswerVerification],
            refine: TypedModule[RefinedAnswer],
        ):
            super().__init__()
            self.draft = draft
            self.verify = verify
            self.refine = refine

        def forward(self, context, question):
            draft = self.draft(context=context, question=question).draft
            notes = self.verify(context=context, question=question, draft=draft).notes
            answer = self.refine(context=context, question=question, draft=draft, notes=notes).answer
            return dspy.Prediction(answer=answer)

    class DirectSupport(TypedModule[SupportSelection]):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportSelection)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    class ReasonedSupport(DirectSupport):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportSelection, reasoning=True)

    class DirectExtraction(TypedModule[SupportedExtraction]):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportedExtraction)

        def forward(self, context, question, evidence):
            return self.predict(context=context, question=question, evidence=evidence)

    class ReasonedExtraction(DirectExtraction):
        def __init__(self):
            super().__init__()
            self.predict = _native(SupportedExtraction, reasoning=True)

    class DirectDraft(TypedModule[ReadingDraft]):
        def __init__(self):
            super().__init__()
            self.predict = _native(ReadingDraft)

        def forward(self, context, question):
            return self.predict(context=context, question=question)

    class ReasonedDraft(DirectDraft):
        def __init__(self):
            super().__init__()
            self.predict = _native(ReadingDraft, reasoning=True)

    class DirectVerification(TypedModule[AnswerVerification]):
        def __init__(self):
            super().__init__()
            self.predict = _native(AnswerVerification)

        def forward(self, context, question, draft):
            return self.predict(context=context, question=question, draft=draft)

    class ReasonedVerification(DirectVerification):
        def __init__(self):
            super().__init__()
            self.predict = _native(AnswerVerification, reasoning=True)

    class DirectRefinement(TypedModule[RefinedAnswer]):
        def __init__(self):
            super().__init__()
            self.predict = _native(RefinedAnswer)

        def forward(self, context, question, draft, notes):
            return self.predict(context=context, question=question, draft=draft, notes=notes)

    class ReasonedRefinement(DirectRefinement):
        def __init__(self):
            super().__init__()
            self.predict = _native(RefinedAnswer, reasoning=True)

    registry.register(ReadingAnswer, Direct, id="direct", description=Direct.__doc__ or "")

    @registry.adapter("direct")
    def adapt_direct(build: Build) -> Direct:
        return Direct()

    registry.register(
        ReadingAnswer,
        SupportThenExtract,
        id="decomposed",
        description=SupportThenExtract.__doc__ or "",
        children={"support": SupportSelection, "extract": SupportedExtraction},
    )

    @registry.adapter("decomposed")
    def adapt_decomposed(build: Build) -> SupportThenExtract:
        return SupportThenExtract(support=build.child("support"), extract=build.child("extract"))

    registry.register(
        ReadingAnswer,
        DraftVerifyRefine,
        id="reviewed",
        description=DraftVerifyRefine.__doc__ or "",
        children={"draft": ReadingDraft, "verify": AnswerVerification, "refine": RefinedAnswer},
    )

    @registry.adapter("reviewed")
    def adapt_reviewed(build: Build) -> DraftVerifyRefine:
        return DraftVerifyRefine(draft=build.child("draft"), verify=build.child("verify"), refine=build.child("refine"))

    registry.register(SupportSelection, DirectSupport, id="support-direct", description=DirectSupport.__doc__ or "")

    @registry.adapter("support-direct")
    def adapt_support_direct(build: Build) -> DirectSupport:
        return DirectSupport()

    registry.register(
        SupportSelection, ReasonedSupport, id="support-reasoned", description=ReasonedSupport.__doc__ or ""
    )

    @registry.adapter("support-reasoned")
    def adapt_support_reasoned(build: Build) -> ReasonedSupport:
        return ReasonedSupport()

    registry.register(
        SupportedExtraction, DirectExtraction, id="extract-direct", description=DirectExtraction.__doc__ or ""
    )

    @registry.adapter("extract-direct")
    def adapt_extract_direct(build: Build) -> DirectExtraction:
        return DirectExtraction()

    registry.register(
        SupportedExtraction, ReasonedExtraction, id="extract-reasoned", description=ReasonedExtraction.__doc__ or ""
    )

    @registry.adapter("extract-reasoned")
    def adapt_extract_reasoned(build: Build) -> ReasonedExtraction:
        return ReasonedExtraction()

    registry.register(ReadingDraft, DirectDraft, id="draft-direct", description=DirectDraft.__doc__ or "")

    @registry.adapter("draft-direct")
    def adapt_draft_direct(build: Build) -> DirectDraft:
        return DirectDraft()

    registry.register(ReadingDraft, ReasonedDraft, id="draft-reasoned", description=ReasonedDraft.__doc__ or "")

    @registry.adapter("draft-reasoned")
    def adapt_draft_reasoned(build: Build) -> ReasonedDraft:
        return ReasonedDraft()

    registry.register(
        AnswerVerification, DirectVerification, id="verify-direct", description=DirectVerification.__doc__ or ""
    )

    @registry.adapter("verify-direct")
    def adapt_verify_direct(build: Build) -> DirectVerification:
        return DirectVerification()

    registry.register(
        AnswerVerification, ReasonedVerification, id="verify-reasoned", description=ReasonedVerification.__doc__ or ""
    )

    @registry.adapter("verify-reasoned")
    def adapt_verify_reasoned(build: Build) -> ReasonedVerification:
        return ReasonedVerification()

    registry.register(RefinedAnswer, DirectRefinement, id="refine-direct", description=DirectRefinement.__doc__ or "")

    @registry.adapter("refine-direct")
    def adapt_refine_direct(build: Build) -> DirectRefinement:
        return DirectRefinement()

    registry.register(
        RefinedAnswer, ReasonedRefinement, id="refine-reasoned", description=ReasonedRefinement.__doc__ or ""
    )

    @registry.adapter("refine-reasoned")
    def adapt_refine_reasoned(build: Build) -> ReasonedRefinement:
        return ReasonedRefinement()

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
        root_signature=ReadingAnswer,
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
