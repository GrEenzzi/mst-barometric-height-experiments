"""Evidence-backed Phase 3 unit and axis conversions."""

from __future__ import annotations

from typing import Sequence

import numpy as np

ADVIO_Y_UP_TO_CANONICAL_Z_UP = np.asarray(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
IDENTITY_SOURCE_TO_CANONICAL = np.eye(3, dtype=np.float64)
QUATERNION_ORDER = ("w", "x", "y", "z")


def advio_acceleration_mps2(values: Sequence[float]) -> np.ndarray:
    """Preserve distributed ADVIO acceleration, already observed in m/s²."""

    return np.asarray(values, dtype=np.float64).copy()


def kpa_to_pa(values: Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * 1000.0


def hpa_to_pa(values: Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * 100.0


def transform_positions(
    xyz: Sequence[Sequence[float]], matrix: np.ndarray
) -> np.ndarray:
    """Apply p_canonical = R_source_to_canonical @ p_raw to row vectors."""

    positions = np.asarray(xyz, dtype=np.float64)
    rotation = np.asarray(matrix, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if rotation.shape != (3, 3):
        raise ValueError("coordinate transform must be 3x3")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12):
        raise ValueError("coordinate transform must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-12):
        raise ValueError("coordinate transform determinant must be +1")
    return positions @ rotation.T


def preserve_wxyz_quaternions(
    values: Sequence[Sequence[float]],
) -> np.ndarray:
    """Retain scalar-first source quaternions without guessing pose semantics."""

    quaternions = np.asarray(values, dtype=np.float64)
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError("quaternions must have shape (N, 4) in wxyz order")
    return quaternions.copy()


def quaternion_validity(values: Sequence[Sequence[float]]) -> np.ndarray:
    quaternions = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(quaternions, axis=1)
    return np.isfinite(quaternions).all(axis=1) & np.isclose(
        norms, 1.0, atol=1e-3
    )


def advio_arkit_tracking_validity(
    position_valid: Sequence[bool],
    orientation_valid: Sequence[bool],
    *,
    sequence_number: int,
) -> np.ndarray:
    """Freeze ADVIO-23 ARKit invalidity while retaining every source row."""

    valid = np.asarray(position_valid, dtype=bool) & np.asarray(
        orientation_valid, dtype=bool
    )
    return valid & (sequence_number != 23)
