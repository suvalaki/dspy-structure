"""Thread-safe metric-call reservations, independent of scoring and search."""

from collections.abc import Callable
from functools import wraps
from threading import Lock
from types import TracebackType
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class BudgetExhaustedError(RuntimeError):
    """A complete evaluation's upper bound does not fit in the remaining budget."""


class BudgetContractError(RuntimeError):
    """A scorer attempted metric work outside its declared reservation."""


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


class MetricBudget:
    """Reserve conservative upper bounds before starting complete evaluations.

    Args:
        limit: Maximum actual metric invocations during this compilation.

    Attributes:
        limit: Positive integer cap on metric invocations. Its unit is calls,
            including metric exceptions, rather than LM requests or tokens.

    Raises:
        ValueError: Limit is not a positive non-boolean integer.

    The optimizer constructs this internal budget for each ``compile`` call.
    Scoring extensions normally receive its reservation through
    ``EvaluationContext.budget``. The counter is safe for native DSPy
    example-level worker threads; it does not enable concurrent architecture
    trials. Historical study expenditure does not reduce a new call's limit.
    """

    def __init__(self, limit: int):
        _positive_integer(limit, "limit")
        self.limit = limit
        self._used = 0
        self._reserved = 0
        self._lock = Lock()

    @property
    def used(self) -> int:
        """Return actual invocations, including invocations whose metric raised."""
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        """Return capacity available for a new reservation.

        This subtracts actual invocations and unused capacity still held by
        open reservations. Capacity returns when a reservation closes without
        spending its entire bound.
        """
        with self._lock:
            return self.limit - self._used - self._reserved

    def reserve(self, bound: int) -> "Reservation":
        """Reserve a positive complete-evaluation upper bound or fail before work.

        The reservation starts immediately; use it as a context manager or call
        ``close`` in a ``finally`` block to release unused capacity.

        Args:
            bound: Positive non-boolean integer upper bound for one complete
                scoring operation. Reserve before starting its metric work.

        Returns:
            Active reservation that atomically accounts for metric invocations.

        Raises:
            ValueError: Bound is not a positive integer.
            BudgetExhaustedError: Available capacity cannot fund the declared
                bound. No metric invocation has started at this point.
        """
        _positive_integer(bound, "bound")
        with self._lock:
            if bound > self.limit - self._used - self._reserved:
                raise BudgetExhaustedError("Remaining metric budget cannot fund a complete evaluation")
            self._reserved += bound
        return Reservation(self, bound)


class Reservation:
    """Count actual metric invocations atomically within one declared bound.

    Construct with :meth:`MetricBudget.reserve`. Custom scoring strategies must
    call wrapped metrics or ``consume`` for every metric invocation. Calls made
    outside this interface cannot be observed or enforced.

    Attributes:
        bound: Declared upper bound for this scoring operation.
        used: Actual permitted invocations, including metrics that raised.
        breached: Sticky flag indicating refused work after the bound or after
            closing, even if native evaluation caught the original error.

    Closing releases unused capacity. A successful context-manager exit raises
    ``BudgetContractError`` when ``breached`` is set, preventing a caught breach
    from silently publishing a partial evaluation as a complete score.
    """

    def __init__(self, budget: MetricBudget, bound: int):
        self._budget = budget
        self.bound = bound
        self._used = 0
        self._active = True
        self._breached = False

    @property
    def used(self) -> int:
        """Return the actual number of permitted metric invocations."""
        with self._budget._lock:
            return self._used

    @property
    def breached(self) -> bool:
        """Report a contract violation even if an evaluator caught its error."""
        with self._budget._lock:
            return self._breached

    def consume(self) -> None:
        """Account for one invocation immediately before executing a metric.

        Prefer ``wrap`` for ordinary metric functions. Use this method for an
        equivalent explicit accounting boundary in a custom scorer. Failed
        metrics still spend the invocation already counted here.

        Raises:
            BudgetContractError: The bound is exhausted or the reservation is
                closed. Refused work does not increase actual consumption.
        """
        with self._budget._lock:
            if not self._active or self._used >= self.bound:
                self._breached = True
                raise BudgetContractError("Metric invocation exceeded or outlived its reservation")
            self._used += 1
            self._budget._used += 1
            self._budget._reserved -= 1

    def wrap(self, metric: Callable[P, R]) -> Callable[P, R]:
        """Wrap a metric without changing its arguments or return value.

        Accounting happens before execution, so raised metrics consume budget.
        The wrapper accepts optional trace arguments exactly as the metric does.

        Args:
            metric: Application callable with any native metric signature.

        Returns:
            Callable preserving the metric's arguments, return value, name and
            exception behavior while adding atomic pre-invocation accounting.
            Calling it after exhaustion or close raises BudgetContractError
            before invoking the application metric.
        """

        @wraps(metric)
        def counted(*args: P.args, **kwargs: P.kwargs) -> R:
            self.consume()
            return metric(*args, **kwargs)

        return counted

    def close(self) -> None:
        """Release unused capacity; repeated closing is harmless."""
        with self._budget._lock:
            if self._active:
                self._budget._reserved -= self.bound - self._used
                self._active = False

    def __enter__(self) -> "Reservation":
        with self._budget._lock:
            if not self._active:
                raise BudgetContractError("A closed reservation cannot be reused")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
        if exc_type is None and self.breached:
            raise BudgetContractError("A metric reservation was breached during evaluation")
