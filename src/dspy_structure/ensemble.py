"""Explicit presentation ensembles over native DSPy decision predictions.

Members keep the same action space and meanings, changing only presentation
order. DSPy owns native requests, caching and tracing. Pooling produces model
preferences, not calibrated probabilities that a program is globally optimal.
"""

import copy
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, get_args

import dspy
import numpy as np
from dspy.clients.base_lm import BaseLM
from dspy.experimental import Choice
from dspy.utils.callback import BaseCallback

from dspy_structure.decision import DecisionEvidence, DecisionMiddleware
from dspy_structure.sampler import DecisionSampler


class PermutationStrategy(Protocol):
    """Plan exactly n permutations of unchanged stable string choice IDs."""

    def __call__(self, ids: tuple[str, ...], n: int) -> Sequence[tuple[str, ...]]: ...


class AggregationStrategy(Protocol):
    """Pool validated native member evidence, retaining exactly its stable IDs.

    Values are passed without intermediate normalization. Strategies own any
    normalization they need; this preserves tiny positive mass for log pooling.
    """

    def __call__(self, members: Sequence[Mapping[str, float]]) -> dict[str, float]: ...


def _count(n: int) -> None:
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")


def _seed(seed: int | None) -> None:
    if seed is not None and type(seed) is not int:
        raise ValueError("permutation seed must be an integer or None")


def _ids(ids: tuple[str, ...]) -> None:
    if not ids or any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("choices require distinct nonempty string IDs")


@dataclass(frozen=True)
class RandomPermutations:
    """IID uniform shuffles using a local RNG, reset on each invocation.

    A fixed seed and identical IDs reproduce the same presentation plan. Repeated
    permutations are allowed; this is sampling with replacement. Independence
    refers to the randomized design, not to independent model knowledge.
    """

    seed: int | None = 0

    def __post_init__(self):
        _seed(self.seed)

    def __call__(self, ids: tuple[str, ...], n: int) -> tuple[tuple[str, ...], ...]:
        _count(n)
        _ids(ids)
        rng = random.Random(self.seed)
        orders = []
        for _ in range(n):
            order = list(ids)
            rng.shuffle(order)
            orders.append(tuple(order))
        return tuple(orders)


@dataclass(frozen=True)
class BalancedPermutations:
    """Rotate a seeded random base by floor(member * choices / n) positions.

    Each candidate visits every slot equally when n is a multiple of the number
    of choices. Smaller n spreads exposure across slots but is not full balance.
    Members are correlated rotations, not IID permutation samples.
    """

    seed: int | None = 0

    def __post_init__(self):
        _seed(self.seed)

    def __call__(self, ids: tuple[str, ...], n: int) -> tuple[tuple[str, ...], ...]:
        _count(n)
        _ids(ids)
        base = list(ids)
        random.Random(self.seed).shuffle(base)
        offsets = (index * len(base) // n for index in range(n))
        return tuple(tuple(base[offset:] + base[:offset]) for offset in offsets)


def _matrix(members: Sequence[Mapping[str, float]], *, logarithms: bool = False) -> tuple[tuple[str, ...], np.ndarray]:
    if not members or not isinstance(members[0], Mapping):
        raise ValueError("pooling requires at least one probability mapping")
    ids = tuple(members[0])
    _ids(ids)
    rows = []
    for member in members:
        if not isinstance(member, Mapping) or set(member) != set(ids):
            raise ValueError("all probability mappings must have exactly the same choice IDs")
        if any(type(member[key]) not in (int, float) for key in ids):
            raise ValueError("probabilities must be numeric, not Boolean")
        values = np.asarray([member[key] for key in ids], dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or values.max() <= 0:
            raise ValueError("probabilities require finite nonnegative positive mass")
        if logarithms:
            # Take logs BEFORE normalization: positive tiny weights must not
            # underflow into false zero vetoes in the geometric pool.
            with np.errstate(divide="ignore"):
                logs = np.log(values)
            maximum = logs.max()
            rows.append(logs - (maximum + np.log(np.exp(logs - maximum).sum())))
        else:
            # Scale before summing to avoid overflow for unnormalised weights.
            values = values / values.max()
            rows.append(values / values.sum())
    return ids, np.asarray(rows)


def _distribution(ids: tuple[str, ...], values: np.ndarray) -> dict[str, float]:
    values = values / values.sum()
    return dict(zip(ids, values.tolist(), strict=True))


@dataclass(frozen=True)
class MeanProbability:
    """Arithmetic mean of normalized preferences, aligned by stable ID."""

    def __call__(self, members: Sequence[Mapping[str, float]]) -> dict[str, float]:
        ids, values = _matrix(members)
        return _distribution(ids, values.mean(axis=0))


@dataclass(frozen=True)
class MeanLogProbability:
    """Normalized geometric mean, equivalent to softmax of mean finite logits.

    Native probabilities suffice: softmax removes each member's log-normalizer.
    Exact zeros veto that candidate; no common positive support is an error.
    There is no hidden epsilon floor, sharpening or calibration claim.
    """

    def __call__(self, members: Sequence[Mapping[str, float]]) -> dict[str, float]:
        ids, values = _matrix(members, logarithms=True)
        logs = values.mean(axis=0)
        if not np.isfinite(logs).any():
            raise ValueError("log pooling has no common positive support; use MeanProbability instead")
        return _distribution(ids, np.exp(logs - logs.max()))


def _strategies(
    n: int, permutation: PermutationStrategy | None, aggregation: AggregationStrategy | None
) -> tuple[PermutationStrategy, AggregationStrategy]:
    _count(n)
    permutation = RandomPermutations() if permutation is None else permutation
    aggregation = MeanProbability() if aggregation is None else aggregation
    if not callable(permutation) or not callable(aggregation):
        raise TypeError("permutation and aggregation must be callable strategies")
    return permutation, aggregation


def _member_inputs(inputs: dict[str, Any], orders: Mapping[str, tuple[str, ...]]) -> dict[str, Any]:
    """Order known candidate catalogs too; never rewrite arbitrary application JSON.

    Full catalogs retain excluded candidates, placed after current choices. If
    several questions share IDs, the first question defines shared catalog order.
    Other input content, including history and source text, is unchanged.
    """
    priorities = tuple(dict.fromkeys(value for order in orders.values() for value in order))
    result = copy.deepcopy(inputs)
    for name, value in result.items():
        if isinstance(value, DecisionEvidence):
            updates = {}
            for field in ("architectures", "implementations"):
                catalog = getattr(value, field)
                order = [key for key in priorities if key in catalog] + [
                    key for key in catalog if key not in priorities
                ]
                updates[field] = {key: catalog[key] for key in order}
            result[name] = value.model_copy(update=updates)
    return result


class EnsembleDecisionPredictor(dspy.Predict):
    """Compose n ordinary native DSPy Choice predictors and pool preferences.

    Args:
        signature: Native Signature with only Choice outputs and string labels.
        n: Positive number of presentations per call, not a generation parameter.
        permutation: Callable planning n permutations per output. Defaults to
            RandomPermutations(seed=0); complete plans are validated before calls.
        aggregation: Callable pooling member distributions by stable ID. Defaults
            to MeanProbability. The sampler still makes just one seeded draw.
        callbacks: Ordinary native DSPy callbacks; member calls retain tracing.

    Native LM/config/demos/signature overrides follow Predict's per-call inputs;
    nonempty generation config and non-native decision models are rejected.
    Inputs/demos/criteria are detached per member. Errors fail the whole call,
    without a partial pool or fallback. Sync orchestration delegates to native
    dspy.Ensemble with all members, then applies the selected probability pool.
    Its empty dispatcher template is compiled once at construction, outside
    evaluation; each forward gets an independent copy with its prepared members.
    Native Ensemble has no async forward; the async path awaits native member calls sequentially instead of
    moving blocking work into a cancellation-abandoning worker thread.
    ``confidence`` is the largest pooled preference, not calibrated correctness.
    """

    def __init__(
        self,
        signature: type[dspy.Signature] | str,
        *,
        n: int = 8,
        permutation: PermutationStrategy | None = None,
        aggregation: AggregationStrategy | None = None,
        callbacks: list[BaseCallback] | None = None,
    ):
        super().__init__(signature, callbacks=callbacks)
        self.n = n
        self.permutation, self.aggregation = _strategies(n, permutation, aggregation)
        # Native Ensemble.compile is construction, not an inference step. In
        # particular, MLflow instruments it as optimizer compilation; invoking
        # it inside forward can reset an owning native evaluation callback.
        self._dispatcher = dspy.Ensemble(size=None).compile([])

    @classmethod
    def from_predictor(
        cls,
        predictor: dspy.Predict,
        *,
        n: int = 8,
        permutation: PermutationStrategy | None = None,
        aggregation: AggregationStrategy | None = None,
    ) -> "EnsembleDecisionPredictor":
        """Copy a plain native Predict's signature, LM, fields and demonstrations.

        Custom Predict subclasses are rejected rather than losing their behavior.
        The wrapper borrows the LM; application code still owns its lifecycle.
        """
        if type(predictor) is not dspy.Predict:
            raise TypeError("from_predictor requires a plain native dspy.Predict")
        signature = predictor.signature
        if not isinstance(signature, type) or not issubclass(signature, dspy.Signature):
            raise TypeError("from_predictor requires a native DSPy Signature")
        result = cls(
            signature,
            n=n,
            permutation=permutation,
            aggregation=aggregation,
            callbacks=list(predictor.callbacks),
        )
        result.lm = predictor.lm
        result.config = copy.deepcopy(predictor.config)
        result.fields = copy.deepcopy(predictor.fields)
        result.demos = copy.deepcopy(predictor.demos)
        return result

    def _members(self, **kwargs):
        lm, config, signature, demos, inputs = self._forward_preprocess(**kwargs)
        if not isinstance(lm, BaseLM) or getattr(lm, "supports_decision_requests", False) is not True:
            raise TypeError("ensemble requires a native decision LM")
        if config:
            raise ValueError("native decision ensembles do not accept generation config")
        if not signature.output_fields:
            raise ValueError("ensemble requires at least one Choice output")
        annotations, ids, criteria, plans = {}, {}, {}, {}
        # Preflight every plan, including later questions, before any LM call.
        for name, field in signature.output_fields.items():
            annotation = field.annotation
            if not isinstance(annotation, type) or not issubclass(annotation, Choice):
                raise ValueError("ensemble supports only native Choice output fields")
            annotations[name] = annotation
            ids[name] = get_args(annotation.model_fields["value"].annotation)
            _ids(ids[name])
            probe = dspy.Predict(signature)
            probe.fields = copy.deepcopy(self.fields)
            if set(probe.fields.get(name, {})) - {"criteria", "instructions"}:
                raise ValueError("ensemble supports choice criteria/instructions, not decision weights")
            criteria[name] = probe.get_criteria(name)
            orders = tuple(tuple(order) for order in self.permutation(ids[name], self.n))
            if len(orders) != self.n or any(
                len(order) != len(ids[name]) or set(order) != set(ids[name]) for order in orders
            ):
                raise ValueError("permutation strategy must return n complete permutations of unchanged choice IDs")
            plans[name] = orders
        members = []
        for index in range(self.n):
            member = dspy.Predict(signature)
            member.set_lm(lm)
            member.fields = copy.deepcopy(self.fields)
            member.demos = copy.deepcopy(demos)
            orders = {name: plan[index] for name, plan in plans.items()}
            for name, order in orders.items():
                member.set_criteria(name, {key: copy.deepcopy(criteria[name][key]) for key in order})
            members.append((member, _member_inputs(inputs, orders)))
        return signature, annotations, ids, inputs, members

    def _pool(self, signature, annotations, ids, inputs, predictions):
        outputs = {}
        for name, annotation in annotations.items():
            distributions = [getattr(prediction, name).probabilities for prediction in predictions]
            # Align and validate even when a custom aggregation strategy is used.
            if any(not isinstance(row, Mapping) or set(row) != set(ids[name]) for row in distributions):
                raise ValueError("member probabilities must preserve exactly the choice IDs")
            aligned = [{key: row[key] for key in ids[name]} for row in distributions]
            # Validate without round-tripping through normalized floats: an
            # intermediate underflow must not invent a zero veto for log pools.
            _matrix(aligned, logarithms=True)
            pooled = self.aggregation(aligned)
            if not isinstance(pooled, Mapping) or set(pooled) != set(ids[name]):
                raise ValueError("aggregation must preserve exactly the choice IDs")
            _, normalized = _matrix([{key: pooled[key] for key in ids[name]}])
            probabilities = _distribution(ids[name], normalized[0])
            best = max(probabilities, key=lambda key: probabilities[key])
            outputs[name] = annotation(value=best, confidence=probabilities[best], probabilities=probabilities)
        return self._forward_postprocess([outputs], signature, **inputs)

    def forward(self, **kwargs):
        signature, annotations, ids, inputs, members = self._members(**kwargs)
        # DSPy supplies run-all-members/collect behavior. A per-call copy avoids
        # mutating the template or sharing another call's evidence/member list.
        program = self._dispatcher.deepcopy()
        program.programs = [partial(member, **values) for member, values in members]
        return self._pool(signature, annotations, ids, inputs, program())

    async def aforward(self, **kwargs):
        signature, annotations, ids, inputs, members = self._members(**kwargs)
        predictions = [await member.acall(**values) for member, values in members]
        return self._pool(signature, annotations, ids, inputs, predictions)


class EnsembleDecisionSampler(DecisionSampler):
    """A DecisionSampler configured with an ensemble native decision predictor.

    This is a construction convenience, not a second optimization loop. It
    inherits context middleware, validation and one seeded weighted choice from
    DecisionSampler. Its predictor runs the individual native predictions and
    pools their probabilities. Middleware prepares shared context once; native
    member calls retain normal DSPy caching and tracing.

    Args:
        lm: Separately supplied native decision-capable DSPy LM.
        seed: Seed for the inherited weighted draw and native random fallback.
        n: Positive number of presentations per logical decision.
        permutation: Member presentation strategy; defaults to RandomPermutations.
        aggregation: Member probability pool; defaults to MeanProbability.
        middleware: Inherited shared decision-context stages. None uses the
            standard defaults; an explicit tuple replaces them.
        max_context_chars: Inherited prepared-context character bound.
    """

    def __init__(
        self,
        *,
        lm: BaseLM,
        seed: int | None = None,
        n: int = 8,
        permutation: PermutationStrategy | None = None,
        aggregation: AggregationStrategy | None = None,
        middleware: Sequence[DecisionMiddleware] | None = None,
        max_context_chars: int = 65536,
    ):
        permutation, aggregation = _strategies(n, permutation, aggregation)
        super().__init__(
            lm=lm,
            seed=seed,
            predictor_factory=partial(EnsembleDecisionPredictor, n=n, permutation=permutation, aggregation=aggregation),
            middleware=middleware,
            max_context_chars=max_context_chars,
        )
