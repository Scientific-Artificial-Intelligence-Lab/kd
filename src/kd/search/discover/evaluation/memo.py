
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Protocol

import torch

from kd.core.evaluator import EvaluationResult




DEFAULT_CAPACITY = 10_000


@dataclass(frozen=True)
class _Entry:

    result: EvaluationResult
    coefficients: list[Any] | None
    dtype: torch.dtype | None
    device: torch.device | None

    @classmethod
    def of(cls, result: EvaluationResult) -> _Entry:
        bare = replace(result, coefficients=None, residuals=None)
        fitted = result.coefficients
        if fitted is None:
            return cls(bare, None, None, None)
        return cls(bare, fitted.tolist(), fitted.dtype, fitted.device)

    def restore(self) -> EvaluationResult:
        if self.coefficients is None:
            return replace(self.result)
        fitted = torch.tensor(self.coefficients, dtype=self.dtype, device=self.device)
        return replace(self.result, coefficients=fitted)


class ExpressionEvaluator(Protocol):

    def evaluate_expression(self, expr: str) -> EvaluationResult:
        pass


class CandidateMemo:

    def __init__(
        self, evaluator: ExpressionEvaluator, capacity: int = DEFAULT_CAPACITY
    ) -> None:
        self.evaluator = evaluator
        self._capacity = capacity
        self._entries: OrderedDict[str, _Entry] = OrderedDict()

    def evaluate(self, expression: str) -> EvaluationResult:
        entry = self._entries.get(expression)
        if entry is None:
            entry = _Entry.of(self.evaluator.evaluate_expression(expression))
            self._entries[expression] = entry
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
        else:
            self._entries.move_to_end(expression)
        return entry.restore()
