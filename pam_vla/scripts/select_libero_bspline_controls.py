"""Audit a fixed B-spline sketch capacity on sampled LIBERO-10 demonstrations."""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np

from flower.datasets.utils.sketch_targets import (
    arc_phase_targets,
    decode_bspline_coefficients,
    fit_constrained_bspline,
)


def sample_anchors(length, count, rng):
    # Exclude the terminal frame: its remaining path is always exactly zero.
    indices = np.arange(max(0, length - 1))
    if len(indices) <= count:
        return indices
    bins = np.array_split(indices, count)
    return np.asarray([rng.choice(group) for group in bins])


def path_errors(path, control_points, num_samples=64):
    coefficients, basis, _ = fit_constrained_bspline(
        path, control_points, num_samples=num_samples
    )
    target = np.concatenate(
        [np.zeros((1, 7)), arc_phase_targets(path, num_samples - 1)], axis=0
    )
    decoded = decode_bspline_coefficients(coefficients[1:], basis)
    difference = decoded - target
    return float(np.sqrt(np.mean(np.square(difference)))), float(np.max(np.abs(difference)))


def step_rms(dataset_paths):
    squared_sum = 0.0
    element_count = 0
    for dataset_path in dataset_paths:
        with h5py.File(dataset_path, "r") as dataset:
            for demo in dataset["data"].values():
                joints = np.asarray(demo["obs/joint_states"], dtype=np.float64)
                difference = np.diff(joints, axis=0)
                squared_sum += float(np.square(difference).sum())
                element_count += difference.size
    if element_count == 0:
        raise ValueError("No adjacent joint-state pairs in the demonstrations")
    return np.sqrt(squared_sum / element_count), element_count


def audit_task(dataset_path, candidates, demos_per_task, anchors_per_demo, rng):
    errors = {count: [] for count in candidates}
    with h5py.File(dataset_path, "r") as dataset:
        demos = sorted(dataset["data"], key=lambda key: int(key.removeprefix("demo_")))
        if not demos:
            raise ValueError(f"No demonstrations in {dataset_path}")
        chosen = sorted(rng.choice(len(demos), size=min(demos_per_task, len(demos)), replace=False))
        for index in chosen:
            joints = np.asarray(dataset["data"][demos[index]]["obs/joint_states"])
            for anchor in sample_anchors(len(joints), anchors_per_demo, rng):
                path = joints[anchor:]
                for count in candidates:
                    errors[count].append(path_errors(path, count)[0])
    if not errors[candidates[0]]:
        raise ValueError(f"No nonterminal anchors in {dataset_path}")
    return {count: np.asarray(values) for count, values in errors.items()}


def select_capacity(task_errors, candidates, max_error, quantile):
    if max_error is None:
        return None
    for count in candidates:
        if all(
            len(errors[count]) and np.quantile(errors[count], quantile) <= max_error
            for errors in task_errors.values()
        ):
            return count
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("PAM_LIBERO_DATASET_ROOT", Path.home() / "Documents/data")),
        help="Directory containing the libero_10 demonstration directory",
    )
    parser.add_argument("--candidates", type=int, nargs="+", default=[6, 8, 10, 12, 14, 16, 18, 20, 21, 22, 23, 24, 25, 26, 28, 32, 40, 48, 56, 64])
    parser.add_argument("--demos-per-task", type=int, default=25)
    parser.add_argument("--anchors-per-demo", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quantile", type=float, default=0.90)
    parser.add_argument(
        "--max-error", type=float, default=None,
        help="Override the full-dataset adjacent-frame joint RMS threshold (rad)",
    )
    args = parser.parse_args()
    if args.demos_per_task < 1 or args.anchors_per_demo < 1:
        parser.error("sampling counts must be positive")
    if not 0 < args.quantile <= 1:
        parser.error("quantile must be in (0, 1]")
    if args.max_error is not None and not (np.isfinite(args.max_error) and args.max_error > 0):
        parser.error("max-error must be finite and positive")
    candidates = sorted(set(args.candidates))
    if not candidates or candidates[0] < 4 or candidates[-1] > 64:
        parser.error("cubic control-point counts must be between 4 and 64")

    from libero.libero.benchmark import get_benchmark

    benchmark = get_benchmark("libero_10")()
    dataset_paths = [
        args.data_root / benchmark.get_task_demonstration(index)
        for index in range(benchmark.get_num_tasks())
    ]
    delta_step, element_count = step_rms(dataset_paths)
    max_error = delta_step if args.max_error is None else args.max_error
    rng = np.random.default_rng(args.seed)
    task_errors = {}
    for dataset_path in dataset_paths:
        task_errors[dataset_path.stem.removesuffix("_demo")] = audit_task(
            dataset_path, candidates, args.demos_per_task, args.anchors_per_demo, rng
        )

    print(f"delta_step={delta_step:.8f} rad from {element_count} adjacent-frame joint differences (including holds)")
    print(f"threshold={max_error:.8f} rad ({'delta_step' if args.max_error is None else 'override'})")
    print(f"seed={args.seed} demos/task<={args.demos_per_task} anchors/demo<={args.anchors_per_demo}")
    print(f"error=RMS over 64 phase samples x 7 joints (rad); per-task q={args.quantile:g}")
    print("M  tokens  pooled_median  pooled_q  worst_task_q  worst_task")
    for count in candidates:
        pooled = np.concatenate([task[count] for task in task_errors.values()])
        worst_task = max(task_errors, key=lambda name: np.quantile(task_errors[name][count], args.quantile))
        worst = np.quantile(task_errors[worst_task][count], args.quantile)
        print(
            f"{count:2d} {count - 1:7d} {np.median(pooled):14.5f} "
            f"{np.quantile(pooled, args.quantile):9.5f} {worst:13.5f}  {worst_task}"
        )
    print("\nPer-task quantiles (rad):")
    print("task  anchors  " + "  ".join(f"M={count}" for count in candidates))
    for name, errors in task_errors.items():
        values = "  ".join(f"{np.quantile(errors[count], args.quantile):.5f}" for count in candidates)
        print(f"{name}  {len(errors[candidates[0]])}  {values}")
    selected = select_capacity(task_errors, candidates, max_error, args.quantile)
    if selected is None:
        print(f"No candidate meets per-task q={args.quantile:g} threshold={max_error:.8f} rad.")
    else:
        print(f"Selected M={selected} among tested candidates: every task's q={args.quantile:g} is <= {max_error:.8f} rad.")


if __name__ == "__main__":
    main()
