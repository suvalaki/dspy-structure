"""Prewritten HotpotQA strategies and 192 complete, explicitly replayable architectures.

The nested registry owns construction; native Optuna sees one categorical choice
of complete architecture. No task input contains a reference answer or gold
supporting fact. Passage/sentence identifiers refer only to supplied context.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, TypeAliasType, cast

import dspy
import optuna
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dspy_structure import Registry, TypedModule

Context = list[tuple[str, list[str]]]
SupportingFacts = list[tuple[str, int]]
PROTOCOL = "hotpotqa_complete_architecture_v4"
MAX_CITATIONS = 8


class _Response(BaseModel):
    """Native response schemas reject additional fields rather than repairing output."""

    model_config = ConfigDict(extra="forbid")


class Citation(_Response):
    """An exact original paragraph title and zero-based sentence index.

    The model copies the title verbatim from TITLE, without adding a sentence
    suffix. This schema validates shape; evaluation checks source membership.
    """

    title: str
    sentence_index: Annotated[int, Field(strict=True, ge=0)]


# A named array alias keeps maxItems when DSPy builds a native response schema.
# Scalar text stays plain str so DSPy preserves numeric-looking strings verbatim.
Citations = TypeAliasType("Citations", Annotated[list[Citation], Field(max_length=MAX_CITATIONS)])


class CitedAnswer(_Response):
    """A text answer and at most eight named citations, common to all architectures."""

    answer: str
    supporting_facts: Citations


class ReasonedAnswer(_Response):
    """Brief reasoning precedes the text answer and at most eight citations."""

    reasoning: str
    answer: str
    supporting_facts: Citations


class VerifiedAnswer(_Response):
    """Verification uses the same text/citation contract as initial answering."""

    final_answer: str
    final_supporting_facts: Citations


class ExtractedFacts(_Response):
    """Keep generated evidence concise enough for the local task model budget."""

    facts: str


class QuestionPlan(_Response):
    """Exactly two subquestions, with no additional generated fields."""

    first_question: str
    second_question: str


_CITATION_INSTRUCTIONS = (
    "Cite at most eight distinct supporting sentences as objects with title and sentence_index. "
    "Copy each exact title from its JSON-quoted TITLE heading and the zero-based index from SENTENCE. "
    "Do not append sentence numbers to titles. Do not invent or repair source identifiers."
)

_SECOND_ANSWER = (
    "Independently derive the answer from evidence, checking comparison words and bridge entities. "
    "Return a short answer. " + _CITATION_INSTRUCTIONS
)
_INDEPENDENT_VERIFY = (
    "Independently answer the question using only the evidence. Check both hops and any comparison. "
    "Return a short answer. " + _CITATION_INSTRUCTIONS
)
_VERIFICATION_PROMPTS = {
    "support": "Check every claimed supporting sentence against the question and answer. Correct unsupported claims using only the evidence. Return the final short answer. "
    + _CITATION_INSTRUCTIONS,
    "critique": "Look for a concrete error: a wrong bridge entity, reversed comparison, incorrect date, or failure to answer the question. Correct the draft only when evidence warrants it. Return a short answer. "
    + _CITATION_INSTRUCTIONS,
}


class HotpotQA(dspy.Signature):
    """Answer a question using the supplied Wikipedia paragraphs and cite supporting sentences."""

    question: str = dspy.InputField()
    context: Context = dspy.InputField(desc="Paragraphs as (title, sentences); sentence indices start at zero.")
    answer: str = dspy.OutputField(desc="A short answer, not an explanation.")
    supporting_facts: SupportingFacts = dspy.OutputField(
        desc="Supporting (paragraph title, zero-based sentence index) pairs."
    )


class SelectEvidence(dspy.Signature):
    """Select supplied paragraphs without consulting reference answers or reference evidence."""

    question: str = dspy.InputField()
    context: Context = dspy.InputField()
    paragraphs: Context = dspy.OutputField()


class PrepareEvidence(dspy.Signature):
    """Prepare cited evidence from selected paragraphs, retaining their original sentence identifiers."""

    question: str = dspy.InputField()
    paragraphs: Context = dspy.InputField()
    evidence: str = dspy.OutputField()


class AnswerQuestion(dspy.Signature):
    """Answer from supplied evidence. Cite at most eight distinct sentences using title/sentence_index objects.

    Copy exact titles from JSON-quoted TITLE headings; copy zero-based indices
    from SENTENCE markers. Never append an index to a title or invent citations.
    """

    question: str = dspy.InputField()
    evidence: str = dspy.InputField(desc='Evidence groups use TITLE "exact paragraph title" and SENTENCE n: text.')
    answer: str = dspy.OutputField(desc="A short factual answer; yes or no when appropriate.")
    supporting_facts: Citations = dspy.OutputField(
        desc="At most eight {title: exact original title, sentence_index: zero-based integer} objects."
    )


class VerifyAnswer(dspy.Signature):
    """Check a fallible answer against supplied evidence and return the best supported short answer and citations."""

    question: str = dspy.InputField()
    evidence: str = dspy.InputField()
    answer: str = dspy.InputField()
    supporting_facts: list[Citation] = dspy.InputField()
    final_answer: str = dspy.OutputField()
    final_supporting_facts: Citations = dspy.OutputField()


class ExtractFacts(dspy.Signature):
    """Extract brief question-relevant facts. Invent nothing.

    Preserve exact JSON-quoted TITLE headings and original SENTENCE n: markers
    beside the facts they support. Never append an index to a paragraph title.
    """

    question: str = dspy.InputField()
    passages: str = dspy.InputField()
    facts: str = dspy.OutputField(desc="Brief facts retaining TITLE/SENTENCE identifiers.")


class PlanQuestions(dspy.Signature):
    """Decompose a multi-hop question into exactly two short questions answerable from the supplied evidence."""

    question: str = dspy.InputField()
    evidence: str = dspy.InputField()
    first_question: str = dspy.OutputField(desc="A short first subquestion.")
    second_question: str = dspy.OutputField(desc="A short second subquestion.")


class ResolveAnswers(dspy.Signature):
    """Reconcile fallible candidate answers using evidence, with a short answer and at most eight citations.

    Citations are title/sentence_index objects. Copy exact titles from TITLE
    headings and zero-based SENTENCE indices, without suffixes or inventions.
    """

    question: str = dspy.InputField()
    evidence: str = dspy.InputField()
    candidates: str = dspy.InputField()
    answer: str = dspy.OutputField()
    supporting_facts: Citations = dspy.OutputField()


class ReasonedQuestion(dspy.Signature):
    """Answer from evidence with brief reasoning followed by a short answer and at most eight named citations.

    Copy exact titles from JSON-quoted TITLE headings and zero-based indices
    from SENTENCE markers. Do not invent citations or append indices to titles.
    """

    question: str = dspy.InputField()
    evidence: str = dspy.InputField(desc='Evidence groups use TITLE "exact paragraph title" and SENTENCE n: text.')
    reasoning: str = dspy.OutputField(desc="Brief reasoning before the answer.")
    answer: str = dspy.OutputField(desc="A short factual answer; yes or no when appropriate.")
    supporting_facts: Citations = dspy.OutputField(desc="At most eight exact title/sentence_index citation objects.")


class IndependentAnswerQuestion(AnswerQuestion):
    __doc__ = _SECOND_ANSWER


class IndependentVerificationQuestion(AnswerQuestion):
    __doc__ = _INDEPENDENT_VERIFY


class SupportVerification(VerifyAnswer):
    __doc__ = _VERIFICATION_PROMPTS["support"]


class CritiqueVerification(VerifyAnswer):
    __doc__ = _VERIFICATION_PROMPTS["critique"]


def _terms(text: str) -> set[str]:
    return {match.group(0) for match in re.finditer(r"[a-z0-9]+", text.lower())} - {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "with",
    }


def _overlap(query: set[str], text: str) -> int:
    return len(query & _terms(text))


def render_context(paragraphs: Context) -> str:
    """Keep original zero-based sentence indices visible after selection."""
    return _render_sentences(
        [(title, index, sentence) for title, sentences in paragraphs for index, sentence in enumerate(sentences)]
    )


def _render_sentences(sentences: Sequence[tuple[str, int, str]]) -> str:
    """Use one unambiguous quoted title per group; indices are separate fields."""
    lines: list[str] = []
    current_title = None
    for title, index, sentence in sentences:
        if title != current_title:
            lines.append("TITLE " + json.dumps(title, ensure_ascii=False))
            current_title = title
        lines.append(f"SENTENCE {index}: {sentence}")
    return "\n".join(lines)


class ParagraphSelector(TypedModule[SelectEvidence]):
    """Deterministic all/top-four/top-six/two-hop lexical paragraph selection."""

    def __init__(self, strategy: str):
        super().__init__()
        self.strategy = strategy

    def forward(self, question: str, context: Context) -> dspy.Prediction:
        if self.strategy == "all":
            indices = list(range(len(context)))
        else:
            query = _terms(question)
            ranked = sorted(
                range(len(context)),
                key=lambda index: (-_overlap(query, context[index][0] + " " + " ".join(context[index][1])), index),
            )
            if self.strategy == "hop":
                # First-hop paragraphs add terms for a second deterministic
                # retrieval pass. Nothing is taken from the gold evidence.
                first = ranked[:2]
                expanded = query | _terms(
                    " ".join(context[index][0] + " " + " ".join(context[index][1]) for index in first)
                )
                remaining = sorted(
                    (index for index in ranked if index not in first),
                    key=lambda index: (
                        -_overlap(expanded, context[index][0] + " " + " ".join(context[index][1])),
                        index,
                    ),
                )
                indices = first + remaining[:2]
            else:
                indices = ranked[: 4 if self.strategy == "top4" else 6]
        # Retain document order so ranking does not silently create a second
        # passage-position variable in the comparison.
        return dspy.Prediction(paragraphs=[(context[index][0], list(context[index][1])) for index in sorted(indices)])


class EvidencePreparation(TypedModule[PrepareEvidence]):
    """Raw cited sentences, twelve lexical sentences, or model-extracted cited facts."""

    def __init__(self, strategy: str):
        super().__init__()
        self.strategy = strategy
        # Predictors persist on the module before evaluation/optimization.
        self.extract = dspy.Predict(ExtractFacts, response_format=ExtractedFacts) if strategy == "facts" else None

    def forward(self, question: str, paragraphs: Context) -> dspy.Prediction:
        evidence = render_context(paragraphs)
        if self.strategy == "sent":
            query = _terms(question)
            sentences = [
                (title, index, sentence) for title, texts in paragraphs for index, sentence in enumerate(texts)
            ]
            selected = sorted(
                sorted(range(len(sentences)), key=lambda index: (-_overlap(query, sentences[index][2]), index))[:12]
            )
            evidence = _render_sentences([sentences[index] for index in selected])
        elif self.extract is not None:
            evidence = self.extract(question=question, passages=evidence).facts
        return dspy.Prediction(evidence=evidence)


class AnswerStrategy(TypedModule[AnswerQuestion]):
    """Direct answer, explicit reasoning, two subanswers, or independent answers plus resolution."""

    def __init__(self, strategy: str):
        super().__init__()
        self.strategy = strategy
        # Static authored signatures retain native named constraints. DSPy's
        # dynamic ChainOfThought/with_instructions helpers currently reject
        # TypeAliasType annotations; no adapter or SDK workaround is installed.
        self.answer = (
            dspy.Predict(ReasonedQuestion, response_format=ReasonedAnswer)
            if strategy == "cot"
            else dspy.Predict(AnswerQuestion, response_format=CitedAnswer)
        )
        self.plan = dspy.Predict(PlanQuestions, response_format=QuestionPlan) if strategy == "decomp" else None
        self.resolve = (
            dspy.Predict(ResolveAnswers, response_format=CitedAnswer) if strategy in {"decomp", "dual"} else None
        )
        self.second = (
            dspy.Predict(IndependentAnswerQuestion, response_format=CitedAnswer) if strategy == "dual" else None
        )

    def forward(self, question: str, evidence: str) -> dspy.Prediction:
        if self.plan is not None:
            plan = self.plan(question=question, evidence=evidence)
            first = self.answer(question=plan.first_question, evidence=evidence)
            second = self.answer(
                question=plan.second_question,
                evidence=evidence + "\nFallible first-hop answer (verify against cited evidence): " + first.answer,
            )
        elif self.second is not None:
            first = self.answer(question=question, evidence=evidence)
            second = self.second(question=question, evidence=evidence)
        else:
            return cast(dspy.Prediction, self.answer(question=question, evidence=evidence))
        candidates = json.dumps(
            [
                {
                    "answer": value.answer,
                    "supporting_facts": [citation.model_dump() for citation in value.supporting_facts],
                }
                for value in (first, second)
            ],
            ensure_ascii=False,
        )
        return cast(
            dspy.Prediction,
            cast(dspy.Predict, self.resolve)(question=question, evidence=evidence, candidates=candidates),
        )


class VerificationStrategy(TypedModule[VerifyAnswer]):
    """Keep a draft, check its evidence, critique it, or independently re-answer and reconcile."""

    def __init__(self, strategy: str):
        super().__init__()
        self.strategy = strategy
        self.check = (
            dspy.Predict(
                SupportVerification if strategy == "support" else CritiqueVerification, response_format=VerifiedAnswer
            )
            if strategy in _VERIFICATION_PROMPTS
            else None
        )
        self.independent = (
            dspy.Predict(IndependentVerificationQuestion, response_format=CitedAnswer) if strategy == "redo" else None
        )
        self.resolve = dspy.Predict(ResolveAnswers, response_format=CitedAnswer) if strategy == "redo" else None

    def forward(self, question: str, evidence: str, answer: str, supporting_facts: list[Citation]) -> dspy.Prediction:
        if self.check is not None:
            return cast(
                dspy.Prediction,
                self.check(question=question, evidence=evidence, answer=answer, supporting_facts=supporting_facts),
            )
        if self.independent is not None:
            second = self.independent(question=question, evidence=evidence)
            candidates = json.dumps(
                [
                    {"answer": answer, "supporting_facts": [citation.model_dump() for citation in supporting_facts]},
                    {
                        "answer": second.answer,
                        "supporting_facts": [citation.model_dump() for citation in second.supporting_facts],
                    },
                ],
                ensure_ascii=False,
            )
            final = cast(dspy.Predict, self.resolve)(question=question, evidence=evidence, candidates=candidates)
            return dspy.Prediction(final_answer=final.answer, final_supporting_facts=final.supporting_facts)
        return dspy.Prediction(final_answer=answer, final_supporting_facts=supporting_facts)


class Pipeline(TypedModule[HotpotQA]):
    """Four selected child strategies; inference is ordinary DSPy/Python calls."""

    def __init__(self, select: dspy.Module, prepare: dspy.Module, answer: dspy.Module, verify: dspy.Module):
        super().__init__()
        self.select, self.prepare, self.answer, self.verify = select, prepare, answer, verify

    def forward(self, question: str, context: Context) -> dspy.Prediction:
        paragraphs = self.select(question=question, context=context).paragraphs
        evidence = self.prepare(question=question, paragraphs=paragraphs).evidence
        draft = self.answer(question=question, evidence=evidence)
        final = self.verify(
            question=question, evidence=evidence, answer=draft.answer, supporting_facts=draft.supporting_facts
        )
        # Only the public root uses HotpotQA's official pair representation.
        # Do not strip suffixes, repair names/indices, deduplicate or consult gold.
        return dspy.Prediction(
            answer=final.final_answer,
            supporting_facts=[(citation.title, citation.sentence_index) for citation in final.final_supporting_facts],
        )


_SELECT = {
    "all": "Keep all ten supplied paragraphs.",
    "top4": "Keep four paragraphs with greatest question-term overlap.",
    "top6": "Keep six paragraphs with greatest question-term overlap.",
    "hop": "Select two question-matching paragraphs, expand the query with their terms, and select two additional paragraphs.",
}
_PREPARE = {
    "raw": "Keep every selected sentence with original source IDs.",
    "sent": "Keep twelve question-overlapping sentences with original source IDs.",
    "facts": "Use one model call to extract concise question-relevant facts with original source IDs.",
}
_ANSWER = {
    "direct": "One direct cited answer.",
    "cot": "One answer with explicit intermediate reasoning.",
    "decomp": "Plan two subquestions, answer each, then synthesize the final answer (four model calls).",
    "dual": "Produce two independently prompted answers, then reconcile against evidence (three model calls).",
}
_VERIFY = {
    "none": "Return the draft unchanged; no verification call.",
    "support": "One additional model call checks citation support and corrects unsupported answers.",
    "critique": "One additional model call checks bridge entities, comparisons and dates.",
    "redo": "Independently re-answer, then reconcile the two answers (two additional model calls).",
}


@dataclass(frozen=True)
class ComparisonPortfolio:
    """Task-owned declarations and exact native trial bindings; no runtime engine."""

    registry: Registry
    component_registry: Registry
    root_signature: type[dspy.Signature]
    architectures: Mapping[str, Mapping[str, str]]
    fingerprint: str


def architecture_catalog() -> dict[str, dict[str, str]]:
    """Map all 192 IDs to exact nested registry selections."""
    return {
        "-".join((select, prepare, answer, verify)): {
            "root": "qa",
            "root::qa.a:select": select,
            "root::qa.a:prepare": prepare,
            "root::qa.a:answer": answer,
            "root::qa.a:verify": verify,
        }
        for select, prepare, answer, verify in product(_SELECT, _PREPARE, _ANSWER, _VERIFY)
    }


def implementation_details() -> dict[str, JsonValue]:
    """Explain each component once; architecture IDs refer to these catalog entries."""
    prompts: dict[str, list[str]] = {
        "facts": [ExtractFacts.instructions],
        "direct": [AnswerQuestion.instructions],
        "cot": [ReasonedQuestion.instructions],
        "decomp": [PlanQuestions.instructions, AnswerQuestion.instructions, ResolveAnswers.instructions],
        "dual": [AnswerQuestion.instructions, _SECOND_ANSWER, ResolveAnswers.instructions],
        "support": [_VERIFICATION_PROMPTS["support"]],
        "critique": [_VERIFICATION_PROMPTS["critique"]],
        "redo": [_INDEPENDENT_VERIFY, ResolveAnswers.instructions],
    }
    details: dict[str, JsonValue] = {
        identifier: {"mechanism": description, "bound_prompts": list(prompts.get(identifier, []))}
        for group in (_SELECT, _PREPARE, _ANSWER, _VERIFY)
        for identifier, description in group.items()
    }
    details["qa"] = {
        "mechanism": "Select paragraphs, prepare evidence, answer, then verify using the four selected child implementations.",
        "bound_prompts": [],
        "output_contract": "Every model response uses a native closed JSON schema with plain text fields. Internal citations are {title, sentence_index} objects, at most eight per answer, converted unchanged to official pairs only at the root. All 192 architectures use these same constraints; no citation repair or gold lookup. Native model max_tokens bounds total output; brief text is requested through instructions.",
    }
    return details


def build_comparison() -> ComparisonPortfolio:
    """Construct explicit declarations; no model call or dataset access occurs."""
    components = Registry()
    components.register(
        HotpotQA,
        Pipeline,
        id="qa",
        children={
            "select": SelectEvidence,
            "prepare": PrepareEvidence,
            "answer": AnswerQuestion,
            "verify": VerifyAnswer,
        },
        description=Pipeline.__doc__ or "",
    )
    components.adapter("qa")(
        lambda build: Pipeline(
            build.child("select"), build.child("prepare"), build.child("answer"), build.child("verify")
        )
    )
    for contract, implementation, strategies in (
        (SelectEvidence, ParagraphSelector, _SELECT),
        (PrepareEvidence, EvidencePreparation, _PREPARE),
        (AnswerQuestion, AnswerStrategy, _ANSWER),
        (VerifyAnswer, VerificationStrategy, _VERIFY),
    ):
        for identifier, description in strategies.items():
            components.register(contract, implementation, id=identifier, description=description)
            components.adapter(identifier)(
                lambda build, implementation=implementation, strategy=identifier: implementation(strategy)
            )
    architectures = architecture_catalog()
    registry = Registry()
    for identifier, params in architectures.items():
        registry.register(HotpotQA, Pipeline, id=identifier)
        registry.adapter(identifier)(
            lambda build, params=params: components.build(HotpotQA, optuna.trial.FixedTrial(dict(params)))
        )
    provenance = {
        "protocol": PROTOCOL,
        "source": Path(__file__).read_text(encoding="utf-8"),
        "architectures": architectures,
    }
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return ComparisonPortfolio(
        registry,
        components,
        HotpotQA,
        MappingProxyType({identifier: MappingProxyType(params) for identifier, params in architectures.items()}),
        fingerprint,
    )
