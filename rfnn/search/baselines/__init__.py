"""TA2 unified strong-baseline search interfaces (research plan §4.2).

Every method exports discrete FlowGraphs and scores them through the
single hard pipeline (``evaluate_and_score``); budgets are enforced on
the primary axis ``n_hard_evaluated`` (plan §2.2).
"""

from rfnn.search.baselines.base import (
    BudgetExhausted,
    HardEvaluator,
    SearchBudget,
    SearchMethod,
    SearchResult,
)

__all__ = [
    "BudgetExhausted",
    "HardEvaluator",
    "SearchBudget",
    "SearchMethod",
    "SearchResult",
]
