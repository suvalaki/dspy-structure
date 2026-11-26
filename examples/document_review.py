"""Optimize a document-review hierarchy with interchangeable flat composites.

Run ``uv run python -m examples.document_review --budget 12 --sampler tpe``.
Fourteen decorated classes provide two implementations for each of seven exact
nominal signatures. Task code uses deterministic text policies, so no LM or
provider credentials are needed. The first two trials are explicitly enqueued
complete hierarchical/flat extraction references; this demonstrates conditional
architecture selection, not search-performance superiority.
"""

import argparse
import json
import re

import dspy
import optuna

from dspy_structure import StructuralOptimizer, TypedModule, get_default_registry, register


class ReviewSignature(dspy.Signature):
    """Extract facts and report violations of the supplied text policies."""

    document: str = dspy.InputField()
    rules: list[str] = dspy.InputField()
    facts: list[str] = dspy.OutputField()
    violations: list[str] = dspy.OutputField()
    approved: bool = dspy.OutputField()


class ExtractionSignature(dspy.Signature):
    """Extract normalized facts from the document."""

    document: str = dspy.InputField()
    facts: list[str] = dspy.OutputField()


class ParsingSignature(dspy.Signature):
    """Split a document into statements for subsequent summarization."""

    document: str = dspy.InputField()
    statements: list[str] = dspy.OutputField()


class SummarySignature(dspy.Signature):
    """Select and normalize facts from parsed statements."""

    statements: list[str] = dspy.InputField()
    facts: list[str] = dspy.OutputField()


class AssessmentSignature(dspy.Signature):
    """Assess all supplied policies against the extracted facts."""

    facts: list[str] = dspy.InputField()
    rules: list[str] = dspy.InputField()
    violations: list[str] = dspy.OutputField()
    approved: bool = dspy.OutputField()


class RuleSignature(dspy.Signature):
    """Decide whether facts violate one require:phrase or forbid:phrase policy."""

    facts: list[str] = dspy.InputField()
    rule: str = dspy.InputField()
    violated: bool = dspy.OutputField()


class CombinationSignature(dspy.Signature):
    """Combine aligned rule flags into a complete violation report."""

    rules: list[str] = dspy.InputField()
    violated: list[bool] = dspy.InputField()
    violations: list[str] = dspy.OutputField()
    approved: bool = dspy.OutputField()


def _statements(document: str) -> list[str]:
    return [part.strip() for part in re.split(r"[.;\n]+", document) if part.strip()]


def _normalize(statement: str) -> str:
    return " ".join(statement.casefold().split())


def _violates(facts: list[str], rule: str, *, whole_words: bool = True) -> bool:
    mode, separator, phrase = rule.partition(":")
    mode, phrase = mode.strip().casefold(), phrase.strip().casefold()
    if not separator or mode not in ("require", "forbid") or not phrase:
        raise ValueError("Policies must use 'require: phrase' or 'forbid: phrase'")
    text = " ".join(facts).casefold()
    present = bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text)) if whole_words else phrase in text
    return not present if mode == "require" else present


@register(id="parse-sentences", description="Split periods, semicolons and newlines.")
class ParseDocument(TypedModule[ParsingSignature]):
    """Parse individual statements across the example's document formats."""

    def forward(self, document: str) -> dspy.Prediction:
        return dspy.Prediction(statements=_statements(document))


@register(id="parse-lines", description="Treat each nonempty line as one statement.")
class ParseDocumentLines(TypedModule[ParsingSignature]):
    """A simpler parser that does not split several sentences on one line."""

    def forward(self, document: str) -> dspy.Prediction:
        return dspy.Prediction(statements=[line.strip() for line in document.splitlines() if line.strip()])


@register(id="summary-all", description="Retain and normalize every parsed statement.")
class Summarize(TypedModule[SummarySignature]):
    """Preserve all facts; summarization here means whitespace/case normalization."""

    def forward(self, statements: list[str]) -> dspy.Prediction:
        return dspy.Prediction(facts=[_normalize(statement) for statement in statements])


@register(id="summary-first", description="Keep only the first statement as a short summary.")
class SummarizeFirst(TypedModule[SummarySignature]):
    """A lossy alternative that can omit facts needed by later rules."""

    def forward(self, statements: list[str]) -> dspy.Prediction:
        return dspy.Prediction(facts=[_normalize(statement) for statement in statements[:1]])


@register(id="extract-hierarchical", description="Parse and summarize using independently selected children.")
class ExtractFacts(TypedModule[ExtractionSignature]):
    """Hierarchical extraction: both child contracts become structural choices."""

    def __init__(self):
        super().__init__()
        self.parse_document = ParseDocument()
        self.summarize = Summarize()

    def forward(self, document: str) -> dspy.Prediction:
        parsed = self.parse_document(document=document)
        return self.summarize(statements=parsed.statements)


@register(id="extract-flat", description="Extract all normalized facts in one module, without child choices.")
class ExtractFactsFlat(TypedModule[ExtractionSignature]):
    """The same external contract, performing both operations in one forward call.

    Pure Python text helpers are reused, but there are no parsing/summarization
    DSPy submodules. Choosing this implementation removes those two parameters.
    """

    def forward(self, document: str) -> dspy.Prediction:
        return dspy.Prediction(facts=[_normalize(statement) for statement in _statements(document)])


@register(id="rule-words", description="Match complete words/phrases instead of substrings.")
class CheckIndividualRule(TypedModule[RuleSignature]):
    """Distinguish encrypted from unencrypted and password from passwordless."""

    def forward(self, facts: list[str], rule: str) -> dspy.Prediction:
        return dspy.Prediction(violated=_violates(facts, rule))


@register(id="rule-substring", description="Use simple case-insensitive substring presence.")
class CheckRuleSubstring(TypedModule[RuleSignature]):
    """A cheaper lexical heuristic with deliberately observable false matches."""

    def forward(self, facts: list[str], rule: str) -> dspy.Prediction:
        return dspy.Prediction(violated=_violates(facts, rule, whole_words=False))


@register(id="combine-all", description="Report every rule with a true violation flag.")
class CombineResults(TypedModule[CombinationSignature]):
    """Combine every individual check, preserving the original policy texts."""

    def forward(self, rules: list[str], violated: list[bool]) -> dspy.Prediction:
        violations = [rule for rule, flag in zip(rules, violated, strict=True) if flag]
        return dspy.Prediction(violations=violations, approved=not violations)


@register(id="combine-first", description="Report only the first violation, if any.")
class CombineResultsFirst(TypedModule[CombinationSignature]):
    """A compact alternative that loses information when several rules fail."""

    def forward(self, rules: list[str], violated: list[bool]) -> dspy.Prediction:
        violations = [rule for rule, flag in zip(rules, violated, strict=True) if flag][:1]
        return dspy.Prediction(violations=violations, approved=not violations)


@register(id="assess-individual", description="Check rules through one reusable child, then combine results.")
class AssessRules(TypedModule[AssessmentSignature]):
    """The rule checker and combiner are independent nested structural choices."""

    def __init__(self):
        super().__init__()
        self.check_individual_rule = CheckIndividualRule()
        self.combine_results = CombineResults()

    def forward(self, facts: list[str], rules: list[str]) -> dspy.Prediction:
        flags = [self.check_individual_rule(facts=facts, rule=rule).violated for rule in rules]
        return self.combine_results(rules=rules, violated=flags)


@register(id="assess-batch", description="Assess all rules in one module without checker/combiner children.")
class AssessRulesBatch(TypedModule[AssessmentSignature]):
    """An additional flat alternative for the entire assessment subtree."""

    def forward(self, facts: list[str], rules: list[str]) -> dspy.Prediction:
        violations = [rule for rule in rules if _violates(facts, rule)]
        return dspy.Prediction(violations=violations, approved=not violations)


@register(id="review-pipeline", description="Extract facts, then assess rules using two selected composites.")
class ReviewDocument(TypedModule[ReviewSignature]):
    """The full seven-node hierarchy requested in the document-review example."""

    def __init__(self):
        super().__init__()
        self.extract_facts = ExtractFacts()
        self.assess_rules = AssessRules()

    def forward(self, document: str, rules: list[str]) -> dspy.Prediction:
        facts = self.extract_facts(document=document).facts
        assessment = self.assess_rules(facts=facts, rules=rules)
        return dspy.Prediction(facts=facts, violations=assessment.violations, approved=assessment.approved)


@register(id="review-unique", description="Deduplicate extracted facts before using the selected assessment subtree.")
class ReviewDocumentUnique(ReviewDocument):
    """Inherit both typed children, while removing redundant facts before review."""

    def forward(self, document: str, rules: list[str]) -> dspy.Prediction:
        facts = list(dict.fromkeys(self.extract_facts(document=document).facts))
        assessment = self.assess_rules(facts=facts, rules=rules)
        return dspy.Prediction(facts=facts, violations=assessment.violations, approved=assessment.approved)


def dataset() -> list[dspy.Example]:
    """Return five explicit gold examples for whole-program structural selection.

    Policies express lexical presence/absence only. Expected facts are written
    independently of candidate helpers. The metric ignores fact/violation order
    and duplicate facts, so both review-root contracts have identical targets.
    """
    cases = [
        (
            "The archive is encrypted. Access is logged.",
            ["require: encrypted", "forbid: password"],
            ["the archive is encrypted", "access is logged"],
            [],
        ),
        (
            "The archive is unencrypted; a password is shared.",
            ["require: encrypted", "forbid: password"],
            ["the archive is unencrypted", "a password is shared"],
            ["require: encrypted", "forbid: password"],
        ),
        (
            "The service is passwordless. Backups are encrypted.",
            ["require: encrypted", "forbid: password"],
            ["the service is passwordless", "backups are encrypted"],
            [],
        ),
        (
            "Logs are disabled.\nA password is shared.",
            ["require: logged", "forbid: password"],
            ["logs are disabled", "a password is shared"],
            ["require: logged", "forbid: password"],
        ),
        (
            "Files are encrypted.\nFiles are encrypted.\nAccess is logged.",
            ["require: encrypted", "require: logged"],
            ["files are encrypted", "access is logged"],
            [],
        ),
    ]
    return [
        dspy.Example(
            document=document, rules=rules, facts=facts, violations=violations, approved=not violations
        ).with_inputs("document", "rules")
        for document, rules, facts, violations in cases
    ]


def metric(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> float:
    """Score complete review correctness, including facts and all violations."""
    return float(
        set(example.facts) == set(prediction.facts)
        and set(example.violations) == set(prediction.violations)
        and example.approved == prediction.approved
    )


def reference_parameters(*, flat: bool = False) -> dict[str, str]:
    """Return complete active parameters for two equally correct architectures.

    Args:
        flat: Choose one extraction module instead of its two-child hierarchy.

    Returns:
        Seven active decisions for the hierarchy or five for flat extraction.
        Both retain hierarchical assessment. Hyphenated IDs need no path escapes.
    """
    root = "root::review-pipeline"
    extraction = "extract-flat" if flat else "extract-hierarchical"
    params = {"root": "review-pipeline", root + ".a:extract_facts": extraction}
    if not flat:
        extraction_path = root + ".a:extract_facts::extract-hierarchical"
        params[extraction_path + ".a:parse_document"] = "parse-sentences"
        params[extraction_path + ".a:summarize"] = "summary-all"
    params[root + ".a:assess_rules"] = "assess-individual"
    assessment_path = root + ".a:assess_rules::assess-individual"
    params[assessment_path + ".a:check_individual_rule"] = "rule-words"
    params[assessment_path + ".a:combine_results"] = "combine-all"
    return params


def describe_program(program: dspy.Module) -> list[dict[str, str]]:
    """Display selected native modules and their registered nominal contracts."""
    signatures = {spec.factory: spec.signature.__name__ for spec in get_default_registry().components}
    return [
        {"path": path, "implementation": type(module).__name__, "signature": signatures[type(module)]}
        for path, module in program.named_sub_modules(skip_compiled=False)
    ]


def _prediction_dict(prediction: dspy.Prediction) -> dict:
    return {"facts": prediction.facts, "violations": prediction.violations, "approved": prediction.approved}


def run(*, budget: int = 12, seed: int = 7, sampler: str = "tpe") -> dict:
    """Optimize an ordinary DSPy student and replay both extraction forms.

    Args:
        budget: Full-evaluation limit, at least two to demonstrate both references.
            Each evaluation scores all five examples.
        seed: Seed for the native sampler.
        sampler: Native Optuna sampler, either tpe or random.

    Returns:
        JSON-compatible portfolios, two reference replays, winning architecture,
        actual conditional trial parameters/scores, prediction and metric calls.
        The first two reference trials are explicitly enqueued, then native search
        continues for the remaining budget. Equal correctness does not prefer a
        flatter, cheaper or faster architecture; no cost objective is configured.

    Raises:
        ValueError: The sampler is unsupported or the budget is below two.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 2:
        raise ValueError("budget must be an integer of at least two")
    if sampler not in ("tpe", "random"):
        raise ValueError("sampler must be tpe or random")
    student = ReviewDocument()
    data = dataset()
    task_sampler = (
        optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
        if sampler == "tpe"
        else optuna.samplers.RandomSampler(seed=seed)
    )
    study = optuna.create_study(direction="maximize", sampler=task_sampler)
    references = {"hierarchical": reference_parameters(), "flat": reference_parameters(flat=True)}
    for params in references.values():
        study.enqueue_trial(params)
    optimizer = StructuralOptimizer(
        metric=metric,
        study=study,
        max_full_evals=budget,
        num_threads=1,
        track_stats=True,
        objective_description="Maximize complete fact extraction and policy-violation correctness.",
    )
    winner = optimizer.compile(student, trainset=data, valset=data)
    reference_replays = {}
    sample = data[0]
    for label, params in references.items():
        replay = optimizer.reconstruct(student, params=params)
        reference_replays[label] = {
            "params": params,
            "tree": describe_program(replay),
            "output": _prediction_dict(replay(**sample.inputs())),
        }
    portfolios = {}
    for spec in get_default_registry().components:
        if spec.signature.__module__ == __name__:
            portfolios.setdefault(spec.signature.__name__, []).append(spec.id)
    return {
        "conditions": "offline deterministic text policies; two complete reference trials explicitly enqueued",
        "sampler": sampler,
        "configuration": {
            "seed": seed,
            "max_full_evals": budget,
            "validation_examples": len(data),
            "enqueued_reference_trials": len(references),
        },
        "portfolio": portfolios,
        "reference_replays": reference_replays,
        "best_score": study.best_value,
        "best_params": study.best_params,
        "best_tree": describe_program(winner),
        "prediction": _prediction_dict(winner(**sample.inputs())),
        "metric_calls": optimizer.budget.used,
        "trials": [{"number": trial.number, "params": trial.params, "score": trial.value} for trial in study.trials],
    }


def main() -> None:
    """Run and print a bounded offline optimization with both extraction shapes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=12, help="Full evaluations, minimum two; five metrics each.")
    parser.add_argument("--seed", type=int, default=7, help="Native sampler seed.")
    parser.add_argument("--sampler", choices=("tpe", "random"), default="tpe")
    args = parser.parse_args()
    if args.budget < 2:
        parser.error("--budget must be at least two to evaluate both reference architectures")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(json.dumps(run(budget=args.budget, seed=args.seed, sampler=args.sampler), indent=2))


if __name__ == "__main__":
    main()
