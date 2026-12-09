"""Sparse weighted least squares and robust Huber IRLS."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.sparse import linalg as sparse_linalg
from scipy.sparse.linalg import MatrixRankWarning

from .height_factor_graph import HeightSystem


@dataclass(frozen=True)
class HeightSolution:
    height_m: np.ndarray
    converged: bool
    iterations: int
    objective: float
    residual_m: np.ndarray
    normalized_residual: np.ndarray
    robust_weight: np.ndarray
    final_information_weight: np.ndarray
    solution_change_history_m: tuple[float, ...]
    robust_weight_change_history: tuple[float, ...]


class SingularHeightSystemError(RuntimeError):
    """Raised when the weighted normal system is singular or non-finite."""


def _weighted_solve(system: HeightSystem, information: np.ndarray) -> np.ndarray:
    if len(information) != system.design.shape[0] or np.any(~np.isfinite(information)) or np.any(information <= 0):
        raise ValueError("positive finite information weights required")
    normal = system.design.T @ system.design.multiply(information[:, None])
    rhs = system.design.T @ (information * system.observation)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            solution = sparse_linalg.spsolve(normal.tocsc(), rhs)
        except (MatrixRankWarning, RuntimeError) as error:
            raise SingularHeightSystemError("singular sparse height system") from error
    if np.any(~np.isfinite(solution)):
        raise SingularHeightSystemError("non-finite sparse height solution")
    residual = system.design @ solution - system.observation
    gradient = system.design.T @ (information * residual)
    if np.linalg.norm(gradient, ord=np.inf) > 1e-5 * max(1.0, np.linalg.norm(rhs, ord=np.inf)):
        raise SingularHeightSystemError("weighted normal equations did not converge")
    return np.asarray(solution, dtype=float)


def solve_height_system(
    system: HeightSystem,
    *,
    robust: bool,
    huber_delta: float = 1.5,
    maximum_iterations: int = 30,
    tolerance: float = 1e-8,
) -> HeightSolution:
    """Solve without accepting a test reference trajectory or labels."""

    if huber_delta <= 0 or maximum_iterations < 1 or tolerance <= 0:
        raise ValueError("positive robust solver settings required")
    base_information = 1.0 / system.variance
    robust_weight = np.ones_like(base_information)
    previous: np.ndarray | None = None
    converged = False
    iteration = 0
    solution_change_history: list[float] = []
    weight_change_history: list[float] = []
    for iteration in range(1, maximum_iterations + 1):
        information = base_information * robust_weight
        solution = _weighted_solve(system, information)
        residual = system.design @ solution - system.observation
        normalized = residual / np.sqrt(system.variance)
        if not robust:
            converged = True
            break
        absolute = np.abs(normalized)
        updated = np.ones_like(absolute)
        mask = absolute > huber_delta
        updated[mask] = huber_delta / absolute[mask]
        solution_change = (
            float("nan")
            if previous is None
            else float(np.max(np.abs(solution - previous)))
        )
        solution_change_history.append(solution_change)
        weight_change_history.append(
            float(np.max(np.abs(updated - robust_weight)))
        )
        if previous is not None and solution_change < tolerance:
            robust_weight = updated
            converged = True
            break
        previous = solution
        robust_weight = updated
    if robust and not converged:
        # A final consistent solve is still returned, but non-convergence is
        # explicit in the result and therefore counted as a failure.
        solution = _weighted_solve(system, base_information * robust_weight)
        residual = system.design @ solution - system.observation
        normalized = residual / np.sqrt(system.variance)
    information = base_information * robust_weight
    objective = float(np.sum(information * np.square(residual)))
    return HeightSolution(
        height_m=solution,
        converged=converged,
        iterations=iteration,
        objective=objective,
        residual_m=np.asarray(residual, dtype=float),
        normalized_residual=np.asarray(normalized, dtype=float),
        robust_weight=robust_weight,
        final_information_weight=information,
        solution_change_history_m=tuple(solution_change_history),
        robust_weight_change_history=tuple(weight_change_history),
    )
