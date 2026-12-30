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

from scripts.video_libero_sketch_trace import SketchTraceVideo
from scripts.visualize_libero_sketches import DEFAULT_DATA_DIR, LiberoSketchVisualizer


class SharedVisualizerTraceVideo(SketchTraceVideo):
    def __init__(self, visualizer, args):
        self.args = args
        self.visualizer = visualizer
        self.img_h = visualizer.img_h
        self.img_w = visualizer.img_w
        self.scale = args.supersample
        self.canvas_h = self.img_h * self.scale
        self.canvas_w = self.img_w * self.scale


def safe_slug(text, max_len=80):
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len] or "task"


def write_repeated(writer, frame_bgr, count):
    for _ in range(max(1, count)):
        writer.write(frame_bgr)


def make_montage(frames, labels, cols=5, pad=8):
    if not frames:
        return None
    height, width = frames[0].shape[:2]
    rows = int(np.ceil(len(frames) / cols))
    canvas = np.full((rows * height + (rows + 1) * pad, cols * width + (cols + 1) * pad, 3), 28, dtype=np.uint8)
    for idx, frame in enumerate(frames):
        row = idx // cols
        col = idx % cols
        y0 = pad + row * (height + pad)
        x0 = pad + col * (width + pad)
        canvas[y0:y0 + height, x0:x0 + width] = frame
        cv2.putText(canvas, labels[idx], (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


class LiberoMultisampleSketchRenderer:
    def __init__(self, args):
        self.args = args
        self.output_dir = args.output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(args.seed)
        self.visualizer = LiberoSketchVisualizer(
            run_dir=args.run_dir,
            data_dir=args.data_dir,
            output=self.output_dir / "_unused.mp4",
            task_idx=0,
            rollout_idx=0,
            device=args.device,
            max_steps=args.max_steps,
        )
        if args.require_benchmark and self.visualizer.benchmark_name != args.require_benchmark:
            raise ValueError(
                f"Run config benchmark is {self.visualizer.benchmark_name!r}, "
                f"but --require-benchmark is {args.require_benchmark!r}."
            )
        self.overlay = SharedVisualizerTraceVideo(self.visualizer, args)

    def sample_candidates(self, data, goal):
        candidates = []
        for candidate_idx in range(self.args.num_candidates):
            with torch.inference_mode():
                action_seq = self.visualizer.model(data, goal).detach().cpu()
            sketches = getattr(self.visualizer.model, "_last_predicted_sketches", None)
            if sketches is None:
                raise RuntimeError("Model did not expose _last_predicted_sketches; is use_sketches enabled?")
            candidates.append({
                "candidate_idx": candidate_idx,
                "action_seq": action_seq,
                "sketches": sketches[0].detach().cpu().numpy(),
            })
        return candidates

    def render_candidates(self, env, obs, sim_state, chain_names, candidates, step_dir, step_idx, chosen_idx):
        frames = []
        labels = []
        for candidate in candidates:
            all_pixels = self.overlay.projected_configs(env, obs, candidate["sketches"], sim_state, chain_names)
            frame_bgr = self.overlay.overlay_sketches(obs["agentview_image"].copy(), all_pixels)
            is_chosen = candidate["candidate_idx"] == chosen_idx
            label = f"candidate {candidate['candidate_idx']}"
            if is_chosen:
                label += " chosen"
                cv2.rectangle(frame_bgr, (1, 1), (self.visualizer.img_w - 2, self.visualizer.img_h - 2), (0, 220, 255), 2)
            cv2.putText(frame_bgr, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(step_dir / f"candidate_{candidate['candidate_idx']:02d}.png"), frame_bgr)
            if is_chosen:
                cv2.imwrite(str(step_dir / "chosen.png"), frame_bgr)
            frames.append(frame_bgr)
            labels.append(label)

        montage = make_montage(frames, labels, cols=min(self.args.num_candidates, self.args.montage_cols))
        if montage is not None:
            cv2.imwrite(str(step_dir / "montage.png"), montage)
        return frames[chosen_idx]

    def render_attempt(self, task_idx, rollout_idx, attempt_dir):
        task = self.visualizer.benchmark_instance.get_task(task_idx)
        task_emb = self.visualizer.benchmark_instance.task_embs[task_idx]
        init_states = self.visualizer.benchmark_instance.get_task_init_states(task_idx)
        init_idx = rollout_idx % len(init_states)
        env = self.visualizer._make_env(task)
        chain_names = self.overlay.chain_names(env)
        video_path = attempt_dir / "rollout_chosen_trace.mp4"
        samples_dir = attempt_dir / "sketch_samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.args.fps,
            (self.visualizer.img_w, self.visualizer.img_h),
        )
        if not writer.isOpened():
            env.close()
            raise RuntimeError(f"Could not open video writer for {video_path}")

        done = False
        steps = 0
        replan_count = 0
        chosen_action_seq = None
        chunk_step = 0
        last_overlay = None
        replan_metadata = []

        try:
            env.reset()
            obs = env.set_init_state(init_states[init_idx])
            for _ in range(5):
                obs, _, _, _ = env.step(np.zeros(7))

            self.visualizer.model.reset()
            while steps < self.args.max_steps and not done:
                if chosen_action_seq is None or chunk_step >= self.visualizer.model.multistep:
                    data, goal = self.visualizer._process_obs(obs, task_emb, task.language)
                    sim_state = copy.deepcopy(env.sim.get_state())
                    candidates = self.sample_candidates(data, goal)
                    chosen_idx = int(self.rng.integers(0, len(candidates)))
                    chosen_action_seq = candidates[chosen_idx]["action_seq"]
                    chunk_step = 0

                    step_dir = samples_dir / f"replan_{replan_count:03d}_env_step_{steps:04d}"
                    step_dir.mkdir(parents=True, exist_ok=True)
                    chosen_frame = self.render_candidates(
                        env, obs, sim_state, chain_names, candidates, step_dir, steps, chosen_idx
                    )
                    last_overlay = chosen_frame.copy()
                    write_repeated(writer, chosen_frame, self.args.sketch_frame_repeat)

                    replan_record = {
                        "replan_idx": replan_count,
                        "env_step": steps,
                        "chosen_candidate": chosen_idx,
                        "sample_dir": str(step_dir.relative_to(attempt_dir)),
                    }
                    (step_dir / "metadata.json").write_text(json.dumps(replan_record, indent=2) + "\n")
                    replan_metadata.append(replan_record)
                    replan_count += 1
                else:
                    frame_rgb = obs["agentview_image"].copy()
                    if self.args.hold_overlay_frames > 0 and last_overlay is not None and chunk_step < self.args.hold_overlay_frames:
                        raw_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                        frame_bgr = cv2.addWeighted(last_overlay, 0.72, raw_bgr, 0.28, 0)
                    else:
                        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    writer.write(frame_bgr)

                action = chosen_action_seq[0, chunk_step].numpy()
                obs, _, done, _ = env.step(action)
                steps += 1
                chunk_step += 1

            if done and self.args.freeze_success_frames > 0:
                final_frame = cv2.cvtColor(obs["agentview_image"].copy(), cv2.COLOR_RGB2BGR)
                write_repeated(writer, final_frame, self.args.freeze_success_frames)
        finally:
            writer.release()
            env.close()
            gc.collect()

        return {
            "task_idx": task_idx,
            "language": task.language,
            "rollout_idx": rollout_idx,
            "init_idx": init_idx,
            "success": bool(done),
            "steps": steps,
            "replan_frames": replan_count,
            "num_candidates": self.args.num_candidates,
            "video": str(video_path.relative_to(self.output_dir)),
            "sketch_samples": str(samples_dir.relative_to(self.output_dir)),
            "replans": replan_metadata,
        }

    def keep_attempt(self, task_idx, attempt_dir, metadata):
        task_slug = safe_slug(metadata["language"])
        task_dir = self.output_dir / f"task_{task_idx:02d}_{task_slug}"
        dest_dir = task_dir / f"success_init_{metadata['init_idx']:03d}_rollout_{metadata['rollout_idx']:03d}"
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        task_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(attempt_dir), str(dest_dir))
        metadata["example_dir"] = str(dest_dir.relative_to(self.output_dir))
        metadata["video"] = str((dest_dir / "rollout_chosen_trace.mp4").relative_to(self.output_dir))
        metadata["sketch_samples"] = str((dest_dir / "sketch_samples").relative_to(self.output_dir))
        for replan in metadata["replans"]:
            replan["sample_dir"] = str((dest_dir / replan["sample_dir"]).relative_to(self.output_dir))
        (dest_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata

    def discard_attempt(self, task_idx, attempt_dir, metadata):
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
        metadata["video"] = str((dest_dir / "rollout_chosen_trace.mp4").relative_to(self.output_dir))
        metadata["sketch_samples"] = str((dest_dir / "sketch_samples").relative_to(self.output_dir))
        for replan in metadata["replans"]:
            replan["sample_dir"] = str((dest_dir / replan["sample_dir"]).relative_to(self.output_dir))
        (dest_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata

    def run_task(self, task_idx):
        task = self.visualizer.benchmark_instance.get_task(task_idx)
        print(f"\nTask {task_idx:02d}: {task.language}")
        failures = []
        for attempt in range(self.args.max_attempts_per_task):
            rollout_idx = self.args.start_rollout_idx + attempt
            attempt_dir = self.output_dir / "_tmp" / f"task_{task_idx:02d}_rollout_{rollout_idx:03d}"
            if attempt_dir.exists():
                shutil.rmtree(attempt_dir)
            attempt_dir.mkdir(parents=True, exist_ok=True)
            print(f"  attempt {attempt + 1:02d}/{self.args.max_attempts_per_task}: init {rollout_idx}", flush=True)
            metadata = self.render_attempt(task_idx, rollout_idx, attempt_dir)
            if metadata["success"]:
                kept = self.keep_attempt(task_idx, attempt_dir, metadata)
                print(f"    success: {kept['video']}")
                return kept, failures
            kept_failure = self.discard_attempt(task_idx, attempt_dir, metadata)
            if kept_failure is not None:
                failures.append(kept_failure)
            print(f"    failed after {metadata['steps']} steps")
        return None, failures

    def run(self):
        num_tasks = self.visualizer.benchmark_instance.get_num_tasks()
        task_indices = self.args.task_indices if self.args.task_indices is not None else list(range(num_tasks))
        invalid = [idx for idx in task_indices if idx < 0 or idx >= num_tasks]
        if invalid:
            raise ValueError(f"Invalid task indices {invalid}; benchmark has {num_tasks} tasks")

        successes = []
        failures = []
        insufficient = []
        for task_idx in task_indices:
            success, task_failures = self.run_task(task_idx)
            failures.extend(task_failures)
            if success is None:
                insufficient.append(task_idx)
            else:
                successes.append(success)

        shutil.rmtree(self.output_dir / "_tmp", ignore_errors=True)
        summary = {
            "benchmark": self.visualizer.benchmark_name,
            "num_candidates": self.args.num_candidates,
            "successes": successes,
            "failures_kept": failures,
            "insufficient": insufficient,
        }
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        self.write_csv(successes, self.output_dir / "summary.csv")
        print(f"\nSaved summary to {summary_path}")
        print(f"Successful examples: {len(successes)}")
        if insufficient:
            print(f"No successful sampled rollout for tasks: {insufficient}")
            if not self.args.allow_insufficient_success:
                raise RuntimeError("Some tasks did not produce a successful sampled rollout")

    @staticmethod
    def write_csv(rows, path):
        fields = [
            "task_idx", "language", "rollout_idx", "init_idx", "steps", "replan_frames",
            "num_candidates", "video", "sketch_samples", "example_dir",
        ]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fields})


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render one successful LIBERO-10 rollout per task, sampling multiple stochastic sketch traces at each replan frame."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("output/libero10_multisample_sketch_renders"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--require-benchmark", default="libero_10")
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--num-candidates", type=int, default=5)
    parser.add_argument("--max-attempts-per-task", type=int, default=50)
    parser.add_argument("--start-rollout-idx", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--supersample", type=int, default=4)
    parser.add_argument("--sketch-frame-repeat", type=int, default=8)
    parser.add_argument("--hold-overlay-frames", type=int, default=8)
    parser.add_argument("--freeze-success-frames", type=int, default=40)
    parser.add_argument("--montage-cols", type=int, default=5)
    parser.add_argument("--keep-failures", action="store_true")
    parser.add_argument("--allow-insufficient-success", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed, workers=True)
    renderer = LiberoMultisampleSketchRenderer(args)
    renderer.run()


if __name__ == "__main__":
    main()
