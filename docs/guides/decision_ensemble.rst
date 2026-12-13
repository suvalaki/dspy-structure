Ensemble native decisions across presentation orders
====================================================

A native decision model can prefer an option partly because of where it appears.
This optional predictor presents the same semantic choices in several orders,
aligns the returned probabilities by their original IDs, then combines them.
It selects pre-existing programs; it does not generate code or create another
optimization loop. Position effects in LLM judging motivate testing this approach,
but do not establish that it improves a particular decision model. See
`Shi et al., Judging the Judges <https://arxiv.org/abs/2406.07791>`_.

Start with :doc:`middleware` for evidence preparation. An ensemble sampler is an
explicit opt-in; ordinary ``DecisionSampler`` behavior and the
currently running studies do not change.

One ordinary DSPy predictor
------------------------------

.. code-block:: python

   import dspy
   from dspy.experimental import Choice
   from dspy_structure.ensemble import (
       EnsembleDecisionPredictor, RandomPermutations, MeanProbability,
   )

   class SelectProgram(dspy.Signature):
       """Choose the program most likely to improve validation accuracy."""

       evidence: str = dspy.InputField()
       selection: Choice[("direct", "One prediction."),
                         ("review", "Predict, then review.")] = dspy.OutputField(
           desc="Most promising complete program."
       )

   # decision_lm is an explicitly supplied native decision-capable DSPy LM.
   # Constructing this predictor does not call it.
   predictor = EnsembleDecisionPredictor(
       SelectProgram,
       n=8,
       permutation=RandomPermutations(seed=0),
       aggregation=MeanProbability(),
   )
   predictor.set_lm(decision_lm)
   # Calling predictor(evidence=...) makes eight native decision predictions.

``EnsembleDecisionPredictor`` subclasses native ``dspy.Predict``. Its result is a
native ``dspy.Prediction`` with rich ``Choice`` output values, including pooled
probabilities. Multiple string-labeled Choice output fields are supported. An
existing predictor can instead be wrapped with
``EnsembleDecisionPredictor.from_predictor(predictor, n=..., permutation=...,
aggregation=...)``. Native LM configuration, criteria, instructions and
demonstrations are retained in detached member copies. No provider, transport or
decision-adapter subclass is required.
``from_predictor`` accepts a plain native ``dspy.Predict``, rejecting custom
subclasses rather than silently discarding their behavior. The application owns
the borrowed LM's lifetime. Each output question is pooled separately; these
marginal distributions do not describe a joint distribution over output tuples.
Native decision-capable LMs are required, generation configuration is rejected,
and an invalid member response fails the whole call without a partial fallback.

Synchronous dispatch reuses DSPy's existing ``dspy.Ensemble(size=None)``. An
empty native dispatcher is compiled once when the predictor is constructed;
``forward`` does not compile another optimizer. Each call makes an isolated copy
through native ``Module.deepcopy`` and binds its prepared member predictors and
inputs. Native Ensemble runs all members and collects their outputs, then the
specialized predictor aligns candidate IDs and applies the selected probability
pool. The temporary bound callables are not separately prompt-optimized modules.
``size=None`` runs every member, rather than randomly selecting a subset. Native
Ensemble has no async forward method, so the async predictor path awaits native
members sequentially and applies the same pool afterward. It does not move
blocking work into an abandoned worker thread; this is not a guarantee that
cancellation aborts an already-issued HTTP request. Neither path adds a transport
or logging layer.

Each member changes presentation order, not meaning. Its native criteria and
matching ``DecisionEvidence.architectures``/``implementations`` keyed catalogs
follow that order; excluded catalog entries remain after the active choices.
If several questions share catalog IDs, the first question determines shared
catalog order. This does not rewrite arbitrary dictionaries or embedded text.
Candidate IDs, descriptions, program definitions, observations and scores remain
the same. Responses are mapped back by label before pooling; the first slot is
never mistaken for a different program. Per-call copies avoid modifying the
caller's predictor or evidence.

Choose the ensemble sampler
----------------------------------------

.. code-block:: python

   from dspy_structure.decision import (
       ContractContext, ExcludeEvaluated, ObjectiveContext, TrialHistory,
   )
   from dspy_structure.ensemble import EnsembleDecisionSampler

   sampler = EnsembleDecisionSampler(
       lm=decision_lm,
       seed=7,
       n=8,
       middleware=(
           ExcludeEvaluated(),
           ContractContext(),
           ObjectiveContext(metric="accuracy", scale=(0, 100)),
           TrialHistory(),
           # Keep architecture/task/code stages here when the application uses
           # them. Preparation runs once, before the predictor's ensemble.
       ),
   )

Supplying middleware replaces the whole default tuple. List all stages required
by the experiment, including its architecture catalog. ``EnsembleDecisionSampler``
is a thin ``DecisionSampler`` subclass that constructs an
``EnsembleDecisionPredictor`` internally. Inherited context middleware prepares
the call once, then the configured predictor computes its distribution. Choice
restrictions copy that configured predictor, retaining its ensemble settings.
The existing action-contract guards still apply. This neither adds choices nor
changes completed-choice exclusion. The sampler makes one seeded weighted draw from the resulting
distribution. Eight ensemble members are eight decision predictions for that
one suggestion, not eight objective trials or eight evaluated programs.

The native Optuna objective, ``Registry.build`` and ``dspy.Evaluate`` remain
unchanged. The predictor itself is still a native ``dspy.Predict`` subclass;
there is no extra middleware framework or separate sampling loop.

For an explicitly configured predictor instead of the convenience subclass,
the same composition is available on the base sampler:

.. code-block:: python

   from functools import partial
   from dspy_structure import DecisionSampler
   from dspy_structure.ensemble import EnsembleDecisionPredictor

   sampler = DecisionSampler(
       lm=decision_lm,
       seed=7,
       predictor_factory=partial(EnsembleDecisionPredictor, n=8),
       # middleware=existing_context_stages,
   )

``predictor_factory`` receives the current native Signature class and must
return a ``dspy.Predict``. The sampler binds its configured native LM before
context preparation. The default factory is ordinary ``dspy.Predict``; it makes
one prediction. Both sampler classes use the same context-preparation interface.
The factory runs once for each registered, non-singleton choice that reaches
the sampler. Constructing the predictor makes no model request; inference waits
until context preparation and validation finish. Native fixed/enqueued trial
values bypass sampling, and therefore bypass this factory, by Optuna's design.
Context middleware can modify evidence, instructions and criteria, or restrict
choices, but must retain the factory-selected predictor's concrete class and LM.

``sampler.decision_calls`` continues to count logical decision predictor
invocations. With an ensemble, it is not a count of member predictions or HTTP
requests. Use the native member traces to inspect those calls; native cache hits
may reduce the number of actual requests further.

Native DSPy tracing and caching apply to the member predictions. No custom
logging layer, cache key, or latency counter is added. Increasing ``n`` increases
requested decision work; cache hits can reduce actual model requests. Compare
the quality and cost of an ensemble as a separately declared experimental
condition. Pairwise ranking and map/reduce are outside this interface.

Permutation strategies
----------------------

``RandomPermutations(seed=0)`` draws ``n`` independent uniform permutations per
forward call from a local generator reset to that seed. Identical IDs reproduce
the same plan; use ``seed=None`` for an unseeded plan. This is Monte Carlo averaging over
presentation orders. Repeated orders are allowed; it does not enumerate all
factorially many orders.

``BalancedPermutations(seed=0)`` draws a random base order and rotates it by
offsets ``floor(m*K/n)`` for members ``m = 0, ..., n-1``, where ``K`` is the
current number of choices. When ``n`` is a multiple of ``K``, every candidate
occupies every position equally often. Otherwise coverage is partial or uneven;
in particular eight members cannot cover all positions in a 192-choice question.
The members are dependent and are not uniform independent draws of all ``K!``
orders. Each member is marginally uniform over orders when the base is uniform,
so the arithmetic pool is still unbiased over that randomized base. The
independent-sample concentration bound below does not apply, however, and
repeating a fixed base's rotations need not converge to the full ``K!`` average.
Balance does not remove arbitrary interactions between content and position.
Its local random generator also resets on every invocation.

What the two aggregation strategies mean
--------------------------------------------

Write ``p_m(i)`` for member ``m``'s normalized native probability for semantic
candidate ``i``, after undoing its presentation permutation. There are ``M``
members and ``K`` candidates. Both strategies return a normalized distribution.
These are equal-weight forms of the linear and logarithmic opinion pools;
see `Clemen and Winkler, Aggregating Probability Distributions
<https://people.duke.edu/~clemen/bio/Published%20Papers/39.AggregatingProb-Clemen%26Winkler-Advances-07.PDF>`_.

``MeanProbability``: average the probability distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   \bar p(i) = \frac{1}{M}\sum_{m=1}^{M}p_m(i).

For independent uniform permutations, and a fixed model/input or independent
model randomness, this is an unbiased estimator of the model's
permutation-marginal preference ``E_pi[p_pi(i)]``. The law of large numbers gives
convergence to that preference. Because each probability lies in ``[0, 1]``,
Hoeffding's inequality and a union bound give

.. math::

   \Pr\!\left(\max_i |\bar p(i)-\mathbb E[p_\pi(i)]|\ge\epsilon\right)
   \le \min\{1,\;2K\exp(-2M\epsilon^2)\}.

This is an application of `Hoeffding (1963)
<https://doi.org/10.1080/01621459.1963.10500830>`_ under those independence
assumptions. Correlated model behavior or cache-coupled stochastic responses can
invalidate them. Fixing the seed reproduces the finite sequence; it does not
make this finite average exactly invariant to an arbitrary input reordering.
The bound concerns estimation of the model's own preference, not task accuracy,
calibration or the probability that a program is best.

There are also deterministic guarantees that require no random-permutation
assumption. The arithmetic pool is the forward-KL barycenter:

.. math::

   \bar p = \operatorname*{argmin}_{q\in\Delta_K}
       \frac{1}{M}\sum_m D_{\mathrm{KL}}(p_m\Vert q).

To see this, the objective equals a term independent of ``q`` plus
``D_KL(p_bar || q)``. For any fixed realized categorical label ``y``, convexity
also gives two bounds:

.. math::

   -\log\bar p(y) &\le \frac{1}{M}\sum_m -\log p_m(y),\\
   \|\bar p-e_y\|_2^2 &\le \frac{1}{M}\sum_m\|p_m-e_y\|_2^2.

These are Jensen's inequality for log loss and squared Brier loss, with infinite
log losses interpreted in the usual extended sense. The Brier difference is
exactly the mean squared distance of members from their arithmetic pool.
The comparison is against the *average* member loss, not the best member. In
structural optimization, the identity of a truly best program is not generally
a known categorical reference label; these bounds therefore do not promise
better objective values, search efficiency, or calibration.

``MeanLogProbability``: normalized geometric pooling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   q(i) = \frac{\exp\!\left(\frac{1}{M}\sum_m\log p_m(i)\right)}
                   {\sum_j\exp\!\left(\frac{1}{M}\sum_m\log p_m(j)\right)}.

For positive probabilities this is exactly softmax of the mean logits: if
``p_m = softmax(z_m)``, each member's log normalizer cancels in the final
normalization. Native decision responses need not expose those logits.
This is a geometric consensus rule, not an unbiased estimate of the arithmetic
permutation marginal. A candidate with exactly zero probability from any member
receives zero pooled probability. If no candidate has positive probability in
every member, the pool fails explicitly. There is no hidden epsilon floor.
With common positive support, the geometric pool is the reverse-KL barycenter:

.. math::

   q^* = \operatorname*{argmin}_{q\in\Delta_K}
       \frac{1}{M}\sum_m D_{\mathrm{KL}}(q\Vert p_m).

Here finite-loss ``q`` must be supported on that intersection. Writing
``g(i) = exp(mean_m(log p_m(i)))`` and ``Z = sum_i g(i)``, the objective is
``D_KL(q || q*) - log Z``. Thus its unique minimizer is ``q* = g/Z``.
This identity does not imply the arithmetic pool's universal average-member
log/Brier-loss bounds for geometric pooling.

A useful conditional result explains the balanced option. Suppose a model has
the special form

.. math::

   p_m(i) = \operatorname{softmax}_i\bigl(a_i+b_{\mathrm{position}_m(i)}\bigr).

When each candidate has the same empirical position distribution, averaging
log probabilities makes the position term a candidate-independent constant.
It cancels, yielding ``q = softmax(a)``. This derivation assumes an additive
candidate merit plus position effect. It does not cover content-dependent
interactions, unequal position coverage, or arbitrary native model behavior.
Mean probability does not generally give that exact cancellation.

Both means are invariant when the entire member collection is duplicated. In
contrast, summing logits/log probabilities without dividing by ``M`` changes
the temperature and can make repeated identical evidence artificially sharper.
The returned native Choice confidence is the maximum pooled probability. Treat
it as a diagnostic model preference, not a calibrated success probability.

Custom strategies use the small ``PermutationStrategy`` and
``AggregationStrategy`` callable interfaces. A permutation strategy must return
exactly ``n`` complete permutations of unchanged IDs; all plans are validated
before member inference. An aggregation strategy receives distributions aligned
by ID and must return exactly those IDs with finite nonnegative positive mass.
The predictor validates and normalizes that result before constructing the
native Choice. Neither interface can add a new program to the choice set.

Run the commented offline lesson
------------------------------------

.. code-block:: console

   python -m examples.decision_ensemble

The complete :download:`source <../../examples/decision_ensemble.py>` intercepts
only native System One HTTP requests and rejects real networking. A synthetic
position-sensitive distribution illustrates both pools and exact cancellation
under the special additive-logit assumption. It reads no dataset or real
credentials and demonstrates no real model performance.
It also constructs a real two-choice registry and runs one native Optuna trial
through ``EnsembleDecisionSampler``. Its deterministic task modules use native
evaluation without a task LM. The two ensemble members produce one distribution
and one logical decision call for that trial.

.. doctest::

   >>> from examples.decision_ensemble import run_example
   >>> report = run_example()
   >>> report["native_requests_intercepted"]
   8
   >>> round(report["pooled_probabilities"]["mean_log_probability"]["direct"], 6)
   0.5

For API details, see :doc:`../reference/ensemble`.
