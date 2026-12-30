#!/usr/bin/env python
import argparse
import copy
import csv
import gc
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from pytorch_lightning import seed_everything

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.video_libero_sketch_trace import SketchTraceVideo, open_video_writer
from scripts.visualize_libero_sketches import DEFAULT_DATA_DIR, LiberoSketchVisualizer


class SharedVisualizerTraceVideo(SketchTraceVideo):
    def __init__(self, visualizer, args):
        self.args = args
        self.visualizer = visualizer
        self.img_h = args.viz_res
        self.img_w = args.viz_res
        self.scale = args.supersample
        self.canvas_h = self.img_h * self.scale
        self.canvas_w = self.img_w * self.scale


def safe_slug(text, max_len=80):
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len] or "task"


def write_repeated(writer, frame_bgr, count):
    for _ in range(max(1, count)):
        writer.write(frame_bgr)


class LiberoSketchBatchRenderer:
    def __init__(self, args):
        self.args = args
        self.output_dir = args.output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.visualizer = LiberoSketchVisualizer(
            run_dir=args.run_dir,
            data_dir=args.data_dir,
            output=self.output_dir / "_unused.mp4",
            task_idx=0,
            rollout_idx=0,
            device=args.device,
            max_steps=args.max_steps,
            use_ema=args.use_ema,
        )
        if args.require_benchmark and self.visualizer.benchmark_name != args.require_benchmark:
            raise ValueError(
                f"Run config benchmark is {self.visualizer.benchmark_name!r}, "
                f"but --require-benchmark is {args.require_benchmark!r}."
            )
        self.overlay = SharedVisualizerTraceVideo(self.visualizer, args)

    def render_attempt(self, task_idx, rollout_idx, example_idx, attempt_dir):
        task = self.visualizer.benchmark_instance.get_task(task_idx)
        task_emb = self.visualizer.benchmark_instance.task_embs[task_idx]
        init_states = self.visualizer.benchmark_instance.get_task_init_states(task_idx)
        init_idx = rollout_idx % len(init_states)
        env = self.visualizer._make_env(task)
        action_env = self.visualizer._make_env(task, use_camera_obs=False)
        site_name = self.overlay.eef_site_name(env)
        video_path = attempt_dir / "rollout.mp4"
        frames_dir = attempt_dir / "sketch_frames"
        details_dir = attempt_dir / "spline_details"
        if self.args.save_sketch_frames:
            frames_dir.mkdir(parents=True, exist_ok=True)
        if self.args.save_spline_details:
            details_dir.mkdir(parents=True, exist_ok=True)

        try:
            writer, video_codec = open_video_writer(
                video_path, self.args.fps, (self.overlay.img_w, self.overlay.img_h)
            )
        except RuntimeError:
            env.close()
            action_env.close()
            raise

        done = False
        steps = 0
        replan_count = 0
        decoded_path_samples = 0
        control_point_count = 0
        spline_degree = 0
        knot_vector_size = 0
        distinct_knot_count = 0
        saved_frame_paths = []
        saved_detail_paths = []
        try:
            env.reset()
            obs = env.set_init_state(init_states[init_idx])
            action_env.reset()
            action_env.set_init_state(init_states[init_idx])
            for _ in range(5):
                obs, _, _, _ = env.step(np.zeros(7))

            self.visualizer.model.reset()
            last_paths = None
            while steps < self.args.max_steps and not done:
                will_replan = self.visualizer.model.rollout_step_counter % self.visualizer.model.multistep == 0
                data, goal = self.visualizer._process_obs(obs, task_emb, task.language)
                sim_state = copy.deepcopy(env.sim.get_state())
                with torch.inference_mode():
                    action = self.visualizer.model.step(data, goal).detach().cpu().numpy()

                frame_rgb = self.overlay.capture_viz_frame(env)
                repeat = 1
                frame_path = None
                predicted = getattr(self.visualizer.model, "_last_predicted_sketches", None)
                if will_replan and predicted is not None:
                    details = self.visualizer.decode_predicted_bspline_details(predicted)
                    normalized_coefficients = details["normalized_coefficients"][0].detach().cpu().numpy()
                    generated_coefficients = details["generated_coefficients"][0].detach().cpu().numpy()
                    control_points = details["control_points"][0].detach().cpu().numpy()
                    predicted_path = details["path"][0].detach().cpu().numpy()
                    knot_path = details["knot_path"][0].detach().cpu().numpy()
                    knot_vector = details["knot_vector"]
                    knot_phases = details["knot_phases"]
                    decoded_path_samples = len(predicted_path)
                    control_point_count = len(control_points)
                    spline_degree = details["degree"]
                    knot_vector_size = len(knot_vector)
                    distinct_knot_count = len(knot_phases)
                    action_chunk = self.visualizer.model.pred_action_seq[0].detach().cpu().numpy()
                    bspline_pixels = self.overlay.projected_joint_path(
                        env, obs, predicted_path, sim_state, site_name
                    )
                    control_pixels = self.overlay.projected_joint_path(
                        env, obs, control_points, sim_state, site_name
                    )
                    knot_pixels = self.overlay.projected_joint_path(
                        env, obs, knot_path, sim_state, site_name
                    )
                    action_pixels = self.overlay.projected_action_chunk(
                        env, action_env, action_chunk, sim_state, site_name
                    )
                    frame_bgr = self.overlay.overlay_paths(
                        frame_rgb,
                        bspline_pixels,
                        control_pixels,
                        knot_pixels,
                        action_pixels,
                    )
                    last_paths = (bspline_pixels, control_pixels, knot_pixels, action_pixels)
                    if self.args.plan_pause_frames > 0:
                        for plan_frame in self.overlay.render_plan_frames(
                            frame_rgb,
                            bspline_pixels,
                            control_pixels,
                            knot_pixels,
                            action_pixels,
                            self.args.plan_pause_frames,
                            knot_vector=knot_vector,
                            degree=spline_degree,
                        ):
                            writer.write(
                                self.overlay.annotate_status(
                                    plan_frame, task_idx, example_idx, steps, planning=True
                                )
                            )
                    repeat = self.args.sketch_frame_repeat
                    if self.args.mark_replan_frames:
                        frame_bgr = self.overlay.annotate_replan_frame(frame_bgr)
                    if self.args.save_sketch_frames:
                        frame_path = frames_dir / f"replan_{replan_count:03d}_step_{steps:04d}.png"
                    if self.args.save_spline_details:
                        detail_path = details_dir / f"replan_{replan_count:03d}_step_{steps:04d}.npz"
                        np.savez_compressed(
                            detail_path,
                            normalized_coefficients=normalized_coefficients,
                            generated_coefficients=generated_coefficients,
                            control_points=control_points,
                            degree=np.asarray(spline_degree, dtype=np.int64),
                            knot_vector=knot_vector,
                            knot_phases=knot_phases,
                            knot_path=knot_path,
                            decoded_path=predicted_path,
                            action_chunk=action_chunk,
                            bspline_pixels=bspline_pixels,
                            control_pixels=control_pixels,
                            knot_pixels=knot_pixels,
                            action_pixels=action_pixels,
                        )
                        saved_detail_paths.append(str(detail_path.relative_to(attempt_dir)))
                    replan_count += 1
                elif (
                    self.args.hold_overlay_frames > 0
                    and last_paths is not None
                    and (steps % self.visualizer.model.multistep) < self.args.hold_overlay_frames
                ):
                    frame_bgr = self.overlay.overlay_paths(frame_rgb, *last_paths)
                else:
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                frame_bgr = self.overlay.annotate_status(frame_bgr, task_idx, example_idx, steps)
                if frame_path is not None:
                    cv2.imwrite(str(frame_path), frame_bgr)
                    saved_frame_paths.append(str(frame_path.relative_to(attempt_dir)))
                write_repeated(writer, frame_bgr, repeat)
                obs, _, done, _ = env.step(action)
                steps += 1

            if self.args.freeze_final_frames > 0:
                final_frame = cv2.cvtColor(self.overlay.capture_viz_frame(env), cv2.COLOR_RGB2BGR)
                final_frame = self.overlay.annotate_status(final_frame, task_idx, example_idx, steps, outcome=done)
                write_repeated(writer, final_frame, self.args.freeze_final_frames)
        finally:
            writer.release()
            env.close()
            action_env.close()
            gc.collect()

        return {
            "task_idx": task_idx,
            "language": task.language,
            "rollout_idx": rollout_idx,
            "init_idx": init_idx,
            "example_idx": example_idx,
            "rollout_seed": self.args.seed + task_idx * 1000 + rollout_idx,
            "success": bool(done),
            "steps": steps,
            "replan_frames": replan_count,
            "video": str(video_path.relative_to(self.output_dir)),
            "sketch_frames": saved_frame_paths,
            "checkpoint": str(self.visualizer.checkpoint_path),
            "ema": self.visualizer.use_ema,
            "sketch_representation": self.visualizer.model.sketch_representation,
            "decoded_path_samples": decoded_path_samples,
            "spline_degree": spline_degree,
            "control_point_count": control_point_count,
            "generated_control_point_count": max(0, control_point_count - 1),
            "knot_vector_size": knot_vector_size,
            "distinct_knot_count": distinct_knot_count,
            "interior_knot_count": max(0, distinct_knot_count - 2),
            "action_chunk_steps": int(self.visualizer.model.act_window_size),
            "plan_pause_frames": self.args.plan_pause_frames,
            "plan_pause_seconds": self.args.plan_pause_frames / self.args.fps,
            "viz_resolution": self.overlay.img_w,
            "video_codec": video_codec,
            "spline_details": saved_detail_paths,
        }

    def keep_attempt(self, task_idx, success_idx, attempt_dir, metadata):
        task_slug = safe_slug(metadata["language"])
        task_dir = self.output_dir / f"task_{task_idx:02d}_{task_slug}"
        dest_dir = task_dir / f"success_{success_idx:02d}_init_{metadata['init_idx']:03d}_rollout_{metadata['rollout_idx']:03d}"
        if dest_dir.exists():
            raise FileExistsError(f"Refusing to overwrite completed visualization {dest_dir}")
        task_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(attempt_dir), str(dest_dir))
        metadata["example_dir"] = str(dest_dir.relative_to(self.output_dir))
        metadata["video"] = str((dest_dir / "rollout.mp4").relative_to(self.output_dir))
        metadata["sketch_frames"] = [str((dest_dir / path).relative_to(self.output_dir)) for path in metadata["sketch_frames"]]
        metadata["spline_details"] = [
            str((dest_dir / path).relative_to(self.output_dir)) for path in metadata["spline_details"]
        ]
        (dest_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata

    def keep_fixed_attempt(self, task_idx, attempt_dir, metadata):
        task_slug = safe_slug(metadata["language"])
        task_dir = self.output_dir / f"task_{task_idx:02d}_{task_slug}"
        dest_dir = task_dir / (
            f"demo_{metadata['example_idx']:02d}_init_{metadata['init_idx']:03d}_"
            f"rollout_{metadata['rollout_idx']:03d}"
        )
        if dest_dir.exists():
            raise FileExistsError(f"Refusing to overwrite completed visualization {dest_dir}")
        task_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(attempt_dir), str(dest_dir))
        metadata["example_dir"] = str(dest_dir.relative_to(self.output_dir))
        metadata["video"] = str((dest_dir / "rollout.mp4").relative_to(self.output_dir))
        metadata["sketch_frames"] = [
            str((dest_dir / path).relative_to(self.output_dir)) for path in metadata["sketch_frames"]
        ]
        metadata["spline_details"] = [
            str((dest_dir / path).relative_to(self.output_dir)) for path in metadata["spline_details"]
        ]
        (dest_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata

    def discard_or_keep_failure(self, task_idx, attempt_dir, metadata):
        if not self.args.keep_failures:
            shutil.rmtree(attempt_dir, ignore_errors=True)
            return None
        task_slug = safe_slug(metadata["language"])
        dest_dir = self.output_dir / "failures" / f"task_{task_idx:02d}_{task_slug}_rollout_{metadata['rollout_idx']:03d}"
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(attempt_dir), str(dest_dir))
        metadata["example_dir"] = str(dest_dir.relative_to(self.output_dir))
        metadata["video"] = str((dest_dir / "rollout.mp4").relative_to(self.output_dir))
        metadata["sketch_frames"] = [str((dest_dir / path).relative_to(self.output_dir)) for path in metadata["sketch_frames"]]
        metadata["spline_details"] = [
            str((dest_dir / path).relative_to(self.output_dir)) for path in metadata["spline_details"]
        ]
        (dest_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata

    def run_success_task(self, task_idx):
        successes = []
        failures = []
        task = self.visualizer.benchmark_instance.get_task(task_idx)
        print(f"\nTask {task_idx:02d}: {task.language}")
        for attempt in range(self.args.max_attempts_per_task):
            if len(successes) >= self.args.examples_per_task:
                break
            rollout_idx = self.args.start_rollout_idx + attempt
            attempt_dir = self.output_dir / "_tmp" / f"task_{task_idx:02d}_rollout_{rollout_idx:03d}"
            if attempt_dir.exists():
                shutil.rmtree(attempt_dir)
            attempt_dir.mkdir(parents=True, exist_ok=True)
            seed_everything(self.args.seed + task_idx * 1000 + rollout_idx, workers=True)
            print(f"  attempt {attempt + 1:02d}/{self.args.max_attempts_per_task}: init {rollout_idx}", flush=True)
            metadata = self.render_attempt(task_idx, rollout_idx, len(successes), attempt_dir)
            if metadata["success"]:
                kept = self.keep_attempt(task_idx, len(successes), attempt_dir, metadata)
                successes.append(kept)
                print(f"    success {len(successes)}/{self.args.examples_per_task}: {kept['video']}")
            else:
                kept = self.discard_or_keep_failure(task_idx, attempt_dir, metadata)
                if kept is not None:
                    failures.append(kept)
                print(f"    failed after {metadata['steps']} steps")
        return successes, failures

    def run_fixed_task(self, task_idx):
        examples = []
        task = self.visualizer.benchmark_instance.get_task(task_idx)
        print(f"\nTask {task_idx:02d}: {task.language}")
        for example_idx in range(self.args.examples_per_task):
            rollout_idx = self.args.start_rollout_idx + example_idx
            attempt_dir = self.output_dir / "_tmp" / f"task_{task_idx:02d}_rollout_{rollout_idx:03d}"
            if attempt_dir.exists():
                shutil.rmtree(attempt_dir)
            attempt_dir.mkdir(parents=True, exist_ok=True)
            rollout_seed = self.args.seed + task_idx * 1000 + rollout_idx
            seed_everything(rollout_seed, workers=True)
            print(
                f"  demo {example_idx + 1:02d}/{self.args.examples_per_task}: "
                f"init {rollout_idx}, seed {rollout_seed}",
                flush=True,
            )
            metadata = self.render_attempt(task_idx, rollout_idx, example_idx, attempt_dir)
            kept = self.keep_fixed_attempt(task_idx, attempt_dir, metadata)
            examples.append(kept)
            outcome = "success" if kept["success"] else "failure"
            print(f"    {outcome} after {kept['steps']} steps: {kept['video']}")
        return examples, []

    def run(self):
        num_tasks = self.visualizer.benchmark_instance.get_num_tasks()
        task_indices = self.args.task_indices if self.args.task_indices is not None else list(range(num_tasks))
        invalid = [idx for idx in task_indices if idx < 0 or idx >= num_tasks]
        if invalid:
            raise ValueError(f"Invalid task indices {invalid}; benchmark has {num_tasks} tasks")

        all_examples = []
        all_failures = []
        insufficient = []
        for task_idx in task_indices:
            if self.args.selection == "fixed":
                examples, failures = self.run_fixed_task(task_idx)
            else:
                examples, failures = self.run_success_task(task_idx)
            all_examples.extend(examples)
            all_failures.extend(failures)
            if self.args.selection == "success" and len(examples) < self.args.examples_per_task:
                insufficient.append({"task_idx": task_idx, "successes": len(examples)})

        shutil.rmtree(self.output_dir / "_tmp", ignore_errors=True)
        summary = {
            "benchmark": self.visualizer.benchmark_name,
            "selection": self.args.selection,
            "examples_per_task": self.args.examples_per_task,
            "examples": all_examples,
            "successes": [example for example in all_examples if example["success"]],
            "failures": [example for example in all_examples if not example["success"]],
            "failures_kept": all_failures,
            "insufficient": insufficient,
        }
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        self.write_csv(all_examples, self.output_dir / "summary.csv")
        print(f"\nSaved summary to {summary_path}")
        print(f"Examples: {len(all_examples)}")
        print(f"Successful examples: {sum(example['success'] for example in all_examples)}")
        if insufficient:
            print(f"Insufficient successes: {insufficient}")
            if not self.args.allow_insufficient_success:
                raise RuntimeError("Some tasks did not reach the requested number of successful examples")

    @staticmethod
    def write_csv(rows, path):
        fields = [
            "task_idx",
            "language",
            "example_idx",
            "rollout_idx",
            "init_idx",
            "rollout_seed",
            "success",
            "steps",
            "replan_frames",
            "video",
            "example_dir",
        ]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fields})


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render fixed or success-selected LIBERO-10 examples with sketch-trace videos and PNG frames."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("output/libero10_success_sketch_renders"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--require-benchmark", default="libero_10")
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--selection", choices=("fixed", "success"), default="success")
    parser.add_argument("--examples-per-task", type=int, default=2)
    parser.add_argument("--max-attempts-per-task", type=int, default=50)
    parser.add_argument("--start-rollout-idx", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--viz-res", type=int, default=512)
    parser.add_argument("--supersample", type=int, default=2)
    parser.add_argument("--sketch-frame-repeat", type=int, default=1)
    parser.add_argument("--plan-pause-frames", type=int, default=24)
    parser.add_argument("--hold-overlay-frames", type=int, default=10)
    parser.add_argument("--freeze-final-frames", type=int, default=20)
    parser.add_argument("--save-sketch-frames", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-spline-details", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mark-replan-frames", action="store_true")
    parser.add_argument("--keep-failures", action="store_true")
    parser.add_argument("--allow-insufficient-success", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-label", default="S12")
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed, workers=True)
    renderer = LiberoSketchBatchRenderer(args)
    renderer.run()


if __name__ == "__main__":
    main()
