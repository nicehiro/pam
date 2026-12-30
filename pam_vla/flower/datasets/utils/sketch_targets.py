from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import BSpline


REPRESENTATIONS = {
    "bspline",
    "arc_phase_points",
    "uniform_time_points",
}
CACHE_VERSION = 1


@dataclass(frozen=True)
class SketchTargetConfig:
    representation: str = "bspline"
    num_tokens: int = 11
    num_control_points: int = 12
    spline_degree: int = 3
    spline_samples: int = 64
    anchor_offset: int = 0

    def __post_init__(self) -> None:
        if self.representation not in REPRESENTATIONS:
            raise ValueError(f"Unknown sketch representation: {self.representation}")
        if self.num_tokens < 1:
            raise ValueError("num_tokens must be positive")
        if self.num_control_points < self.spline_degree + 1:
            raise ValueError("A B-spline needs at least degree + 1 control points")
        if self.spline_samples < 2:
            raise ValueError("spline_samples must be at least 2")
        if self.anchor_offset < 0:
            raise ValueError("anchor_offset must be non-negative")

    @property
    def target_shape(self) -> Tuple[int, int]:
        if self.representation == "bspline":
            return self.num_control_points - 1, 7
        return self.num_tokens, 7

    def cache_settings(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TargetNormalizer:
    minimum: np.ndarray
    maximum: np.ndarray

    def __post_init__(self) -> None:
        minimum = np.asarray(self.minimum, dtype=np.float64)
        maximum = np.asarray(self.maximum, dtype=np.float64)
        if minimum.shape != maximum.shape:
            raise ValueError("Normalization bounds must have identical shapes")
        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            raise ValueError("Normalization bounds must be finite")
        if np.any(maximum < minimum):
            raise ValueError("Normalization maxima must not be below minima")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def normalize(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        span = self.maximum - self.minimum
        normalized = np.zeros_like(values, dtype=np.float64)
        np.divide(
            2.0 * (values - self.minimum),
            span,
            out=normalized,
            where=span > 0,
        )
        normalized = np.where(span > 0, normalized - 1.0, 0.0)
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def denormalize(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        span = self.maximum - self.minimum
        return ((values + 1.0) * 0.5 * span + self.minimum).astype(np.float32)


@dataclass(frozen=True)
class PreparedTargetCache:
    cache_dir: Path
    target_paths: Tuple[Path, ...]
    target_min: np.ndarray
    target_max: np.ndarray
    basis: np.ndarray
    phases: np.ndarray

    @property
    def diagnostics(self) -> Dict[str, np.ndarray]:
        return {
            "target_min": self.target_min.copy(),
            "target_max": self.target_max.copy(),
            "basis": self.basis.copy(),
            "phases": self.phases.copy(),
        }


def _validate_joint_path(joint_path: np.ndarray) -> np.ndarray:
    joint_path = np.asarray(joint_path, dtype=np.float64)
    if joint_path.ndim != 2 or joint_path.shape[0] < 1 or joint_path.shape[1] != 7:
        raise ValueError("joint_path must have shape [time, 7] with at least one state")
    if not np.all(np.isfinite(joint_path)):
        raise ValueError("joint_path must be finite")
    return joint_path


def _arc_parameterize(joint_path: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    joint_path = _validate_joint_path(joint_path)
    if joint_path.shape[0] == 1:
        return joint_path, np.zeros(1, dtype=np.float64)

    cumulative = np.concatenate(
        [np.zeros(1, dtype=np.float64), np.cumsum(np.linalg.norm(np.diff(joint_path, axis=0), axis=1))]
    )
    if cumulative[-1] == 0:
        return joint_path[:1], np.zeros(1, dtype=np.float64)

    keep = np.concatenate([[True], np.diff(cumulative) > 0])
    return joint_path[keep], cumulative[keep] / cumulative[-1]


def _interpolate_path(
    sample_phases: np.ndarray,
    path_phases: np.ndarray,
    relative_path: np.ndarray,
) -> np.ndarray:
    if path_phases.shape[0] == 1:
        return np.zeros((sample_phases.shape[0], relative_path.shape[1]), dtype=np.float64)
    return np.stack(
        [np.interp(sample_phases, path_phases, relative_path[:, dim]) for dim in range(relative_path.shape[1])],
        axis=-1,
    )


def arc_phase_targets(joint_path: np.ndarray, num_tokens: int) -> np.ndarray:
    joint_path = _validate_joint_path(joint_path)
    unique_path, path_phases = _arc_parameterize(joint_path)
    sample_phases = np.arange(1, num_tokens + 1, dtype=np.float64) / num_tokens
    relative_path = unique_path - joint_path[0]
    return _interpolate_path(sample_phases, path_phases, relative_path).astype(np.float32)


def uniform_time_targets(joint_path: np.ndarray, num_tokens: int) -> np.ndarray:
    joint_path = _validate_joint_path(joint_path)
    sample_phases = np.arange(1, num_tokens + 1, dtype=np.float64) / num_tokens
    path_phases = np.linspace(0.0, 1.0, joint_path.shape[0], dtype=np.float64)
    relative_path = joint_path - joint_path[0]
    return _interpolate_path(sample_phases, path_phases, relative_path).astype(np.float32)


def clamped_uniform_bspline_knots(
    num_control_points: int,
    degree: int = 3,
) -> np.ndarray:
    if num_control_points < degree + 1:
        raise ValueError("A B-spline needs at least degree + 1 control points")
    num_interior_knots = num_control_points - degree - 1
    interior = np.linspace(0.0, 1.0, num_interior_knots + 2, dtype=np.float64)[1:-1]
    return np.concatenate(
        [np.zeros(degree + 1, dtype=np.float64), interior, np.ones(degree + 1, dtype=np.float64)]
    )


def clamped_uniform_bspline_basis(
    num_control_points: int,
    degree: int = 3,
    phases: Optional[np.ndarray] = None,
) -> np.ndarray:
    knots = clamped_uniform_bspline_knots(num_control_points, degree)
    if phases is None:
        phases = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    phases = np.asarray(phases, dtype=np.float64)
    if phases.ndim != 1 or np.any(phases < 0) or np.any(phases > 1):
        raise ValueError("phases must be a one-dimensional array in [0, 1]")

    coefficients = np.eye(num_control_points, dtype=np.float64)
    basis = np.stack(
        [BSpline(knots, coefficients[index], degree, extrapolate=False)(phases) for index in range(num_control_points)],
        axis=-1,
    )
    if phases.size and phases[0] == 0:
        basis[0] = 0
        basis[0, 0] = 1
    if phases.size and phases[-1] == 1:
        basis[-1] = 0
        basis[-1, -1] = 1
    return basis


def fit_constrained_bspline(
    joint_path: np.ndarray,
    num_control_points: int,
    degree: int = 3,
    num_samples: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint_path = _validate_joint_path(joint_path)
    phases = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    basis = clamped_uniform_bspline_basis(num_control_points, degree, phases)
    coefficients = np.zeros((num_control_points, 7), dtype=np.float64)

    unique_path, path_phases = _arc_parameterize(joint_path)
    if path_phases.shape[0] == 1:
        return coefficients.astype(np.float32), basis, phases

    relative_path = unique_path - joint_path[0]
    sampled_path = _interpolate_path(phases, path_phases, relative_path)
    coefficients[-1] = joint_path[-1] - joint_path[0]
    rhs = sampled_path - basis[:, -1, None] * coefficients[-1]
    coefficients[1:-1] = np.linalg.lstsq(basis[:, 1:-1], rhs, rcond=None)[0]
    return coefficients.astype(np.float32), basis, phases


def decode_bspline_coefficients(coefficients: np.ndarray, basis: np.ndarray) -> np.ndarray:
    coefficients = np.asarray(coefficients)
    basis = np.asarray(basis)
    if coefficients.shape[-2] == basis.shape[-1] - 1:
        anchor = np.zeros((*coefficients.shape[:-2], 1, coefficients.shape[-1]), dtype=coefficients.dtype)
        coefficients = np.concatenate([anchor, coefficients], axis=-2)
    if coefficients.shape[-2] != basis.shape[-1]:
        raise ValueError("Coefficient count does not match the B-spline basis")
    return np.einsum("pm,...md->...pd", basis, coefficients)


def extract_sketch_target(
    joint_path: np.ndarray,
    config: SketchTargetConfig,
) -> np.ndarray:
    if config.representation == "arc_phase_points":
        return arc_phase_targets(joint_path, config.num_tokens)
    if config.representation == "uniform_time_points":
        return uniform_time_targets(joint_path, config.num_tokens)
    coefficients, _, _ = fit_constrained_bspline(
        joint_path,
        config.num_control_points,
        config.spline_degree,
        config.spline_samples,
    )
    return coefficients[1:]


def sequence_target_at_index(
    sequence_dataset: Any,
    index: int,
    config: SketchTargetConfig,
) -> np.ndarray:
    demo_id = sequence_dataset._index_to_demo_id[index]
    demo_start = sequence_dataset._demo_id_to_start_indices[demo_id]
    demo_length = sequence_dataset._demo_id_to_demo_length[demo_id]
    frame_offset = 0 if sequence_dataset.pad_frame_stack else sequence_dataset.n_frame_stack - 1
    anchor = min(index - demo_start + frame_offset + config.anchor_offset, demo_length - 1)
    joint_states = np.asarray(sequence_dataset.get_dataset_for_ep(demo_id, "obs/joint_states"))
    return extract_sketch_target(joint_states[anchor:], config)


def _dataset_identity(sequence_dataset: Any, dataset_path: Path) -> Dict[str, Any]:
    stat = dataset_path.stat()
    return {
        "path": str(dataset_path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "demos": [
            [demo_id, int(sequence_dataset._demo_id_to_demo_length[demo_id])]
            for demo_id in sequence_dataset.demos
        ],
        "num_sequences": len(sequence_dataset),
    }


def _cache_key(dataset_identities: Sequence[Dict[str, Any]], config: SketchTargetConfig) -> str:
    payload = {
        "version": CACHE_VERSION,
        "datasets": dataset_identities,
        "settings": config.cache_settings(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _load_prepared_cache(cache_dir: Path, num_datasets: int) -> PreparedTargetCache:
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["version"] != CACHE_VERSION:
        raise ValueError(f"Unsupported target cache version in {manifest_path}")
    target_paths = tuple(cache_dir / name for name in manifest["target_files"])
    if len(target_paths) != num_datasets or any(not path.is_file() for path in target_paths):
        raise ValueError(f"Incomplete target cache: {cache_dir}")
    return PreparedTargetCache(
        cache_dir=cache_dir,
        target_paths=target_paths,
        target_min=np.load(cache_dir / "target_min.npy"),
        target_max=np.load(cache_dir / "target_max.npy"),
        basis=np.load(cache_dir / "basis.npy"),
        phases=np.load(cache_dir / "phases.npy"),
    )


def _write_prepared_cache(
    cache_dir: Path,
    sequence_datasets: Sequence[Any],
    dataset_identities: Sequence[Dict[str, Any]],
    config: SketchTargetConfig,
) -> None:
    temporary_dir = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}-", dir=cache_dir.parent))
    target_files = []
    minimum = np.full(config.target_shape, np.inf, dtype=np.float64)
    maximum = np.full(config.target_shape, -np.inf, dtype=np.float64)
    try:
        for dataset_index, sequence_dataset in enumerate(sequence_datasets):
            filename = f"targets_{dataset_index:02d}.npy"
            target_files.append(filename)
            targets = np.lib.format.open_memmap(
                temporary_dir / filename,
                mode="w+",
                dtype=np.float32,
                shape=(len(sequence_dataset), *config.target_shape),
            )
            for index in range(len(sequence_dataset)):
                target = sequence_target_at_index(sequence_dataset, index, config)
                if target.shape != config.target_shape or not np.all(np.isfinite(target)):
                    raise ValueError(f"Invalid target at dataset {dataset_index}, index {index}")
                targets[index] = target
                minimum = np.minimum(minimum, target)
                maximum = np.maximum(maximum, target)
            targets.flush()
            del targets

        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            raise ValueError("Cannot normalize an empty target cache")
        normalizer = TargetNormalizer(minimum, maximum)
        for filename in target_files:
            targets = np.load(temporary_dir / filename, mmap_mode="r+")
            targets[...] = normalizer.normalize(targets)
            targets.flush()
            del targets

        if config.representation == "bspline":
            phases = np.linspace(0.0, 1.0, config.spline_samples, dtype=np.float64)
            basis = clamped_uniform_bspline_basis(
                config.num_control_points,
                config.spline_degree,
                phases,
            )
        else:
            phases = np.empty(0, dtype=np.float64)
            basis = np.empty((0, 0), dtype=np.float64)
        np.save(temporary_dir / "target_min.npy", minimum.astype(np.float32))
        np.save(temporary_dir / "target_max.npy", maximum.astype(np.float32))
        np.save(temporary_dir / "basis.npy", basis.astype(np.float32))
        np.save(temporary_dir / "phases.npy", phases.astype(np.float32))
        manifest = {
            "version": CACHE_VERSION,
            "settings": config.cache_settings(),
            "datasets": dataset_identities,
            "target_shape": list(config.target_shape),
            "target_files": target_files,
            "normalization": {"minimum": "target_min.npy", "maximum": "target_max.npy"},
            "basis": "basis.npy",
            "phases": "phases.npy",
        }
        (temporary_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_dir, cache_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise


def prepare_sketch_target_cache(
    sequence_datasets: Sequence[Any],
    dataset_paths: Sequence[os.PathLike[str]],
    config: SketchTargetConfig,
    cache_root: Optional[os.PathLike[str]] = None,
) -> PreparedTargetCache:
    if len(sequence_datasets) != len(dataset_paths) or not sequence_datasets:
        raise ValueError("sequence_datasets and dataset_paths must be non-empty and aligned")

    paths = [Path(path).expanduser().resolve() for path in dataset_paths]
    identities = [_dataset_identity(dataset, path) for dataset, path in zip(sequence_datasets, paths)]
    key = _cache_key(identities, config)
    if cache_root is None:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "flower" / "sketch_targets"
    cache_root = Path(cache_root).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_dir = cache_root / key

    lock_path = cache_root / f"{key}.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not (cache_dir / "manifest.json").is_file():
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            _write_prepared_cache(cache_dir, sequence_datasets, identities, config)
        prepared = _load_prepared_cache(cache_dir, len(sequence_datasets))
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    return prepared
