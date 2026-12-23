
from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from torch import Tensor

from kd.core.evaluator import EvaluationResult
from kd.search.discover.core.tree import trim_to_natural
from kd.search.discover.evaluation.dedup import Deduplicator
from kd.search.discover.tokens.library import Library, Token

FloatArray = NDArray[np.float64]
TokenLike = Token | str
_CONST_NAME = "const"

_DIFFERENCE_STEP = float(np.sqrt(np.finfo(np.float64).eps))


_FITTED_LIMIT = 100_000


def _protected_exp(values: FloatArray) -> FloatArray:
    return np.exp(np.minimum(np.maximum(values, -50.0), 50.0))


def _protected_log(values: FloatArray) -> FloatArray:
    return np.log(np.maximum(np.abs(values), 1e-10))


def _guarded_denominator(right: FloatArray) -> FloatArray:
    return np.add(right, np.copysign(1e-10, np.add(right, 0.0)))


def _protected_div(left: FloatArray, right: FloatArray) -> FloatArray:
    return np.divide(left, _guarded_denominator(right))






_BINARY_FUNCTIONS: dict[str, Callable[[FloatArray, FloatArray], FloatArray]] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": _protected_div,
}
_UNARY_FUNCTIONS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "sin": np.sin,
    "cos": np.cos,
    "exp": _protected_exp,
    "log": _protected_log,
}
TABULAR_OPERATORS: tuple[str, ...] = (*_BINARY_FUNCTIONS, *_UNARY_FUNCTIONS)


class _TermEvaluator(Protocol):
    @property
    def lhs_target(self) -> Tensor: ...

    def build_theta_matrix(
        self, terms: list[str], *, skip_invalid: bool = False
    ) -> tuple[Tensor, list[str]]: ...

    def evaluate_terms(
        self, terms: list[str], *, skip_invalid: bool = False
    ) -> EvaluationResult: ...

    def invalidate_term_cache(self) -> None: ...


def count_tokens(expression: str) -> int:
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid IR syntax: {exc}") from exc
    return _count_ast_node(parsed.body)


def _count_ast_node(root: ast.expr) -> int:
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        count += 1
        if isinstance(node, ast.Name):
            continue
        if isinstance(node, ast.Constant) and _is_number(node.value):
            continue
        if _is_negative_number(node):
            continue
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError(f"Unsupported IR syntax: {type(node).__name__}")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in IR")
        stack.extend(node.args)
    return count


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_negative_number(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and _is_number(node.operand.value)
    )


def fit_constants(
    tokens: Sequence[TokenLike],
    columns: Mapping[str, np.ndarray],
    target: np.ndarray,
) -> FloatArray:
    names = [_token_name(token) for token in tokens]
    n_constants = names.count(_CONST_NAME)
    if n_constants == 0:
        return np.empty(0, dtype=np.float64)
    feature_columns = {
        name: np.asarray(column, dtype=np.float64).reshape(-1)
        for name, column in columns.items()
    }
    target_values = np.asarray(target, dtype=np.float64).reshape(-1)

    with np.errstate(all="ignore"):
        objective = _ScaleFreeObjective(names, feature_columns, target_values)
        result = minimize(
            objective.value,
            np.ones(n_constants, dtype=np.float64),
            jac=objective.gradient,
            method="BFGS",
        )
    constants = np.asarray(result.x, dtype=np.float64)




    constants[~np.isfinite(constants)] = 1.0
    return constants


_NumpyFunction = Callable[..., FloatArray]

_Step = tuple[_NumpyFunction, int, int | None, int]


class _CompiledTraversal:

    def __init__(self, names: Sequence[str], columns: Mapping[str, FloatArray]) -> None:
        self._slots: list[FloatArray] = []
        self._steps: list[_Step] = []
        n_constants = names.count(_CONST_NAME)
        self._constant_slots = [0] * n_constants
        varying: set[int] = set()
        stack: list[int] = []
        constant_index = n_constants
        for name in reversed(names):
            if name == _CONST_NAME:
                constant_index -= 1
                slot = self._new_slot(np.asarray(1.0))
                self._constant_slots[constant_index] = slot
                varying.add(slot)
            elif name in columns:
                slot = self._new_slot(columns[name])
            elif name in _UNARY_FUNCTIONS or name in _BINARY_FUNCTIONS:
                arity = 1 if name in _UNARY_FUNCTIONS else 2
                if len(stack) < arity:
                    raise ValueError("Incomplete tabular token traversal")
                operands = tuple(stack.pop() for _ in range(arity))
                slot = self._add_operation(name, operands, varying)
            else:
                raise ValueError(f"Unsupported tabular token: {name!r}")
            stack.append(slot)
        if len(stack) != 1:
            raise ValueError("Tabular token traversal contains trailing tokens")
        self._root = stack[0]
        self._paths = [self._path_to_root(slot) for slot in self._constant_slots]

    def run(self, constants: FloatArray) -> FloatArray:
        slots = self._slots
        for slot, constant in zip(self._constant_slots, constants, strict=True):
            slots[slot] = constant
        for function, first, second, output in self._steps:
            if second is None:
                slots[output] = function(slots[first])
            else:
                slots[output] = function(slots[first], slots[second])
        return slots[self._root]

    def run_shifted(self, index: int, constant: np.float64) -> FloatArray:
        slots = self._slots
        value: FloatArray = np.asarray(constant)
        for function, sibling, is_left in self._paths[index]:
            if sibling is None:
                value = function(value)
            elif is_left:
                value = function(value, slots[sibling])
            else:
                value = function(slots[sibling], value)
        return value

    def _new_slot(self, value: FloatArray) -> int:
        self._slots.append(value)
        return len(self._slots) - 1

    def _add_operation(
        self, name: str, operands: tuple[int, ...], varying: set[int]
    ) -> int:
        first = operands[0]
        second = operands[1] if len(operands) == 2 else None
        function: _NumpyFunction = (
            _UNARY_FUNCTIONS[name] if second is None else _BINARY_FUNCTIONS[name]
        )
        if varying.isdisjoint(operands):
            return self._new_slot(function(*[self._slots[slot] for slot in operands]))
        if name == "div" and second is not None and second not in varying:

            function = np.divide
            second = self._new_slot(_guarded_denominator(self._slots[second]))
        output = self._new_slot(np.asarray(1.0))
        varying.add(output)
        self._steps.append((function, first, second, output))
        return output

    def _path_to_root(self, slot: int) -> list[tuple[_NumpyFunction, int | None, bool]]:
        path: list[tuple[_NumpyFunction, int | None, bool]] = []
        for function, first, second, output in self._steps:
            if slot == first:
                path.append((function, second, True))
            elif slot == second:
                path.append((function, first, False))
            else:
                continue
            slot = output
        return path


class _ScaleFreeObjective:

    def __init__(
        self,
        names: Sequence[str],
        columns: Mapping[str, FloatArray],
        target: FloatArray,
    ) -> None:
        self._traversal = _CompiledTraversal(names, columns)
        self._target = target
        self._losses: dict[bytes, float] = {}
        self._gradients: dict[bytes, FloatArray] = {}

        self._point = b""

    def value(self, constants: FloatArray) -> float:
        point = constants.tobytes()
        loss = self._losses.get(point)
        if loss is None:
            loss = self._loss_of(self._traversal.run(constants))
            self._losses[point] = loss
            self._point = point
        return loss

    def gradient(self, constants: FloatArray) -> FloatArray:
        point = constants.tobytes()
        known = self._gradients.get(point)
        if known is not None:
            return known
        loss = self.value(constants)
        if self._point != point:
            self._traversal.run(constants)
            self._point = point
        gradient = np.empty(constants.size, dtype=np.float64)
        for index, constant in enumerate(constants.tolist()):
            step = _DIFFERENCE_STEP
            if (constant + step) - constant == 0.0:
                sign = 1.0 if constant >= 0.0 else -1.0
                step = _DIFFERENCE_STEP * sign * max(1.0, abs(constant))
            shifted = constant + step
            shifted_loss = self._loss_of(
                self._traversal.run_shifted(index, np.float64(shifted))
            )
            gradient[index] = (shifted_loss - loss) / (shifted - constant)
        self._gradients[point] = gradient
        return gradient

    def _loss_of(self, candidate: FloatArray) -> float:
        target = self._target
        if candidate.shape != target.shape:
            return math.inf

        denominator = float(np.dot(candidate, candidate))
        if not math.isfinite(denominator) or denominator == 0.0:
            return math.inf
        scale = float(np.dot(candidate, target)) / denominator
        residual = np.subtract(target, np.multiply(candidate, scale))
        loss = float(np.add.reduce(np.multiply(residual, residual))) / target.size
        return loss if math.isfinite(loss) else math.inf


def _constant_positions(names: Sequence[str]) -> dict[int, int]:
    positions: dict[int, int] = {}
    next_index = 0
    for position, name in enumerate(names):
        if name == _CONST_NAME:
            positions[position] = next_index
            next_index += 1
    return positions


def _token_name(token: TokenLike) -> str:
    return token.name if isinstance(token, Token) else token


def _render_tokens(tokens: Sequence[TokenLike], constants: FloatArray) -> str:
    names = [_token_name(token) for token in tokens]
    const_positions = _constant_positions(names)
    stack: list[str] = []
    for position in range(len(names) - 1, -1, -1):
        name = names[position]
        if name == _CONST_NAME:
            stack.append(repr(float(constants[const_positions[position]])))
        elif name in _UNARY_FUNCTIONS:
            if not stack:
                raise ValueError("Incomplete tabular token traversal")
            stack.append(f"{name}({stack.pop()})")
        elif name in _BINARY_FUNCTIONS:
            if len(stack) < 2:
                raise ValueError("Incomplete tabular token traversal")
            left, right = stack.pop(), stack.pop()
            stack.append(f"{name}({left},{right})")
        else:
            stack.append(name)
    if len(stack) != 1:
        raise ValueError("Tabular token traversal contains trailing tokens")
    return stack[0]


class TabularCandidateScorer:

    def __init__(self, evaluator: _TermEvaluator, *, lhs_name: str) -> None:
        self._evaluator = evaluator
        self._lhs_name = lhs_name

    @property
    def lhs_target(self) -> Tensor:
        return self._evaluator.lhs_target

    def evaluate_expression(self, expression: str) -> EvaluationResult:
        result = self._evaluator.evaluate_terms([expression], skip_invalid=False)
        if not result.is_valid:





            return replace(result, lhs_name=self._lhs_name)
        return replace(
            result,
            complexity=count_tokens(expression),
            lhs_name=self._lhs_name,
        )

    def invalidate_term_cache(self) -> None:
        self._evaluator.invalidate_term_cache()


@dataclass(frozen=True, slots=True)
class _FrontEntry:
    expression: str
    complexity: int
    loss: float
    scale: float


class ParetoTracker:

    def __init__(self) -> None:
        self._entries: list[_FrontEntry] = []

    def offer(
        self, expression: str, complexity: int, nmse: float, scale: float
    ) -> None:
        if not math.isfinite(nmse) or not math.isfinite(scale):
            return
        candidate = _FrontEntry(expression, complexity, nmse, scale)
        if any(_dominates(entry, candidate) for entry in self._entries):
            return
        self._entries = [
            entry for entry in self._entries if not _dominates(candidate, entry)
        ]
        self._entries.append(candidate)

    def entries(self) -> list[_FrontEntry]:
        return sorted(self._entries, key=lambda entry: entry.complexity)

    def state(self) -> list[dict[str, object]]:
        return [
            {
                "expression": entry.expression,
                "complexity": entry.complexity,
                "loss": entry.loss,
                "scale": entry.scale,
            }
            for entry in self.entries()
        ]

    @classmethod
    def from_state(cls, state: Sequence[Mapping[str, object]]) -> ParetoTracker:
        tracker = cls()
        for row in state:
            tracker.offer(
                expression=cast(str, row["expression"]),
                complexity=cast(int, row["complexity"]),
                nmse=cast(float, row["loss"]),
                scale=cast(float, row["scale"]),
            )
        return tracker


def _dominates(left: _FrontEntry, right: _FrontEntry) -> bool:
    return left.complexity <= right.complexity and left.loss <= right.loss


class TabularDeduplicator(Deduplicator):

    def __init__(
        self,
        library: Library,
        columns: Mapping[str, np.ndarray],
        target: np.ndarray,
    ) -> None:
        super().__init__(library)
        self._library = library
        self._columns = {
            name: np.asarray(value).copy() for name, value in columns.items()
        }
        self._target = np.asarray(target).copy()
        self._fitted: dict[bytes, str] = {}

    def deduplicate(self, actions: np.ndarray) -> tuple[list[str], np.ndarray]:
        rows = np.asarray(actions, dtype=np.int32)
        if rows.ndim != 2:
            raise ValueError(f"actions must be 2D (B, L), got ndim={rows.ndim}")
        unique: list[str] = []
        positions: dict[bytes, int] = {}
        scatter = np.empty(rows.shape[0], dtype=np.int64)
        for row_index, row in enumerate(rows):
            trimmed = trim_to_natural(row, self._library)
            traversal = trimmed.tobytes()
            if traversal not in positions:
                positions[traversal] = len(unique)
                unique.append(self._fitted_expression(traversal, trimmed))
            scatter[row_index] = positions[traversal]
        return unique, scatter

    def _fitted_expression(self, traversal: bytes, trimmed: np.ndarray) -> str:
        expression = self._fitted.get(traversal)
        if expression is None:
            tokens = [self._library[int(index)] for index in trimmed]
            constants = fit_constants(tokens, self._columns, self._target)
            expression = _render_tokens(tokens, constants)
            if len(self._fitted) >= _FITTED_LIMIT:
                self._fitted.clear()
            self._fitted[traversal] = expression
        return expression


__all__ = [
    "TABULAR_OPERATORS",
    "ParetoTracker",
    "TabularCandidateScorer",
    "count_tokens",
    "fit_constants",
]
