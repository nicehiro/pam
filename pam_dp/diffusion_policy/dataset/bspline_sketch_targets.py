from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
from scipy.interpolate import BSpline


def clamped_uniform_knots(num_control_points: int, degree: int) -> np.ndarray:
    if degree < 1 or num_control_points <= degree:
        raise ValueError("num_control_points must be greater than degree")
    num_interior = num_control_points - degree - 1
    interior = np.linspace(0.0, 1.0, num_interior + 2)[1:-1]
    return np.concatenate(
        [np.zeros(degree + 1), interior, np.ones(degree + 1)]
    )


def bspline_basis_matrix(
    phase: np.ndarray, num_control_points: int, degree: int = 3
) -> np.ndarray:
    phase = np.asarray(phase, dtype=np.float64)
    coefficients = np.eye(num_control_points, dtype=np.float64)
    spline = BSpline(
        clamped_uniform_knots(num_control_points, degree),
        coefficients,
        degree,
        extrapolate=False,
    )
    return np.asarray(spline(phase), dtype=np.float64)


def _validate_path(path: np.ndarray) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or path.shape[0] == 0 or path.shape[1] == 0:
        raise ValueError("path must have shape [N, D] with N, D > 0")
    if not np.all(np.isfinite(path)):
        raise ValueError("path must be finite")
    return path


def resample_arc_length(
    path: np.ndarray,
    num_samples: int = 64,
    epsilon: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    path = _validate_path(path)
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    relative = path - path[0]
    if len(path) == 1:
        return np.zeros((num_samples, path.shape[1]), dtype=np.float64), 0.0

    segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = float(cumulative[-1])
    if total_length < epsilon:
        return np.zeros((num_samples, path.shape[1]), dtype=np.float64), total_length

    keep = np.concatenate([[True], np.diff(cumulative) > epsilon])
    phase = cumulative[keep] / total_length
    values = relative[keep]
    grid = np.linspace(0.0, 1.0, num_samples)
    resampled = np.column_stack(
        [np.interp(grid, phase, values[:, axis]) for axis in range(path.shape[1])]
    )
    resampled[0] = 0.0
    resampled[-1] = relative[-1]
    return resampled, total_length


@dataclass(frozen=True)
class ConstrainedBSplineProjector:
    num_control_points: int
    degree: int = 3
    num_samples: int = 64

    def __post_init__(self) -> None:
        phase = np.linspace(0.0, 1.0, self.num_samples)
        basis = bspline_basis_matrix(
            phase, self.num_control_points, self.degree
        )
        interior_basis = basis[:, 1:-1]
        object.__setattr__(self, "phase", phase)
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "interior_solver", np.linalg.pinv(interior_basis))

    def fit_dense_relative(self, relative_path: np.ndarray) -> np.ndarray:
        relative_path = _validate_path(relative_path)
        if len(relative_path) != self.num_samples:
            raise ValueError(
                f"relative_path must have {self.num_samples} samples"
            )
        coefficients = np.zeros(
            (self.num_control_points, relative_path.shape[1]), dtype=np.float64
        )
        coefficients[-1] = relative_path[-1]
        residual = relative_path - self.basis[:, -1, None] * coefficients[-1]
        coefficients[1:-1] = self.interior_solver @ residual
        return coefficients

    def fit_arc_length(
        self, path: np.ndarray, epsilon: float = 1e-8
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        dense_path, total_length = resample_arc_length(
            path, self.num_samples, epsilon
        )
        coefficients = self.fit_dense_relative(dense_path)
        return coefficients, dense_path, total_length

    def decode(self, coefficients: np.ndarray) -> np.ndarray:
        coefficients = np.asarray(coefficients, dtype=np.float64)
        expected = (self.num_control_points, coefficients.shape[-1])
        if coefficients.ndim != 2 or coefficients.shape != expected:
            raise ValueError("coefficients must have shape [M, D]")
        return self.basis @ coefficients


def precompute_bspline_sketch_targets(
    positions: np.ndarray,
    episode_ends: np.ndarray,
    num_control_points: int,
    degree: int = 3,
    num_path_samples: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    positions = _validate_path(positions)
    episode_ends = np.asarray(episode_ends, dtype=np.int64)
    if not len(episode_ends) or episode_ends[-1] != len(positions):
        raise ValueError("episode_ends must terminate at the final position")

    projector = ConstrainedBSplineProjector(
        num_control_points=num_control_points,
        degree=degree,
        num_samples=num_path_samples,
    )
    workspace_range = float(np.max(np.ptp(positions, axis=0)))
    epsilon = max(workspace_range * 1e-8, np.finfo(np.float64).eps)
    coefficients = np.zeros(
        (len(positions), num_control_points - 1, positions.shape[1]),
        dtype=np.float32,
    )
    paths = np.zeros(
        (len(positions), num_path_samples, positions.shape[1]), dtype=np.float32
    )

    episode_start = 0
    for episode_end in episode_ends:
        episode_end = int(episode_end)
        for anchor in range(episode_start, episode_end):
            fitted, dense_path, _ = projector.fit_arc_length(
                positions[anchor:episode_end], epsilon
            )
            coefficients[anchor] = fitted[1:]
            paths[anchor] = dense_path
        episode_start = episode_end
    return coefficients, paths


def anchor_from_sampler_row(
    sampler_row: Sequence[int], episode_ends: np.ndarray, n_obs_steps: int
) -> int:
    buffer_start, _, sample_start, _ = (int(value) for value in sampler_row)
    episode_idx = int(np.searchsorted(episode_ends, buffer_start, side="right"))
    episode_start = 0 if episode_idx == 0 else int(episode_ends[episode_idx - 1])
    episode_end = int(episode_ends[episode_idx])
    requested_start = buffer_start - sample_start
    anchor = requested_start + n_obs_steps - 1
    return int(np.clip(anchor, episode_start, episode_end - 1))
