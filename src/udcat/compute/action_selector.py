"""Select the best visual action under a per-frame MCU budget."""

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

from udcat.core.uncertainty import Uncertainty


class ComputeAction(str, Enum):
    """Ordered visual processing levels."""

    LOCAL = "local"
    EXPANDED = "expanded"
    ENHANCED = "enhanced"
    GLOBAL = "global"


@dataclass(frozen=True)
class ActionDecision:
    """Decision and diagnostics emitted by the policy."""

    action: ComputeAction
    uncertainty: float
    cost_ms: float
    expected_reduction: float
    value_per_ms: float


class ComputeActionSelector:
    """Choose ``argmax(E[dU] / C)`` among actions within budget.

    The reduction table is intentionally explicit and small so it can be
    calibrated offline and copied to MicroPython without a policy model.
    The trend term ``dU_t`` nudges the effective uncertainty so a rapidly
    degrading state escalates sooner and a recovering state downshifts.
    """

    def __init__(
        self,
        costs_ms: Mapping[ComputeAction, float],
        reductions: Mapping[ComputeAction, Sequence[float]],
        uncertainty_weights: Sequence[float] = (0.30, 0.20, 0.20, 0.15, 0.15),
        delta_gain: float = 0.5,
    ) -> None:
        self._costs = {ComputeAction(k): float(v) for k, v in costs_ms.items()}
        self._reductions = {ComputeAction(k): tuple(float(x) for x in v) for k, v in reductions.items()}
        self._weights = tuple(float(x) for x in uncertainty_weights)
        if len(self._weights) not in (4, 5) or sum(self._weights) <= 0:
            raise ValueError("uncertainty weights must be four or five positive values")
        if not self._costs or set(self._costs) != set(self._reductions):
            raise ValueError("cost and reduction tables must contain the same actions")
        if any(cost <= 0 for cost in self._costs.values()):
            raise ValueError("action costs must be positive")
        self._delta_gain = float(delta_gain)

    def select(
        self,
        uncertainty: Uncertainty,
        budget_ms: float,
        previous_total: float | None = None,
    ) -> ActionDecision:
        """Select the highest expected uncertainty reduction per millisecond.

        ``previous_total`` enables the ``(U_t, dU_t)`` joint decision: a rising
        total raises the effective uncertainty (escalate), a falling one lowers
        it (de-escalate). The recorded ``uncertainty`` is the raw total, not
        the trend-adjusted one.
        """
        raw_total = uncertainty.total(self._weights)
        effective = raw_total
        if previous_total is not None:
            delta = raw_total - float(previous_total)
            effective = max(0.0, min(1.0, raw_total + self._delta_gain * delta))
        feasible = [action for action, cost in self._costs.items() if cost <= budget_ms]
        if not feasible:
            # Degrade gracefully to the cheapest action instead of failing the
            # frame: a budget below every cost must still produce a decision.
            cheapest = min(self._costs, key=self._costs.get)
            feasible = [cheapest]
        bin_index = min(4, int(effective * 5.0))
        scored = []
        for action in feasible:
            table = self._reductions[action]
            reduction = table[min(bin_index, len(table) - 1)]
            scored.append((reduction / self._costs[action], action, reduction))
        value, action, reduction = max(scored, key=lambda item: (item[0], -self._costs[item[1]]))
        return ActionDecision(action, raw_total, self._costs[action], reduction, value)
