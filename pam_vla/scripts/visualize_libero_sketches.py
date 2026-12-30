#!/usr/bin/env python
import argparse
import copy
import gc
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import cv2
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.lifelong.utils import get_task_embs
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera

from flower.datasets.utils.sketch_targets import (
    clamped_uniform_bspline_basis,
    clamped_uniform_bspline_knots,
)
from flower.evaluation.utils import get_checkpoint_i_from_dir, get_config_from_dir, load_class


DEFAULT_DATA_DIR = os.environ.get("PAM_LIBERO_DATASET_ROOT", "/datasets/libero/datasets")


def load_ema_weights(model, ema_weights):
    state_dict = model.state_dict()
    if len(ema_weights) != len(state_dict):
        raise RuntimeError(
            f"EMA state count {len(ema_weights)} does not match model state count {len(state_dict)}"
        )
    ema_state = {}
    for (name, value), ema_value in zip(state_dict.items(), ema_weights):
        if value.shape != ema_value.shape:
            raise RuntimeError(
                f"EMA shape mismatch for {name}: {tuple(ema_value.shape)} != {tuple(value.shape)}"
            )
        ema_state[name] = ema_value
    model.load_state_dict(ema_state)


class LiberoSketchVisualizer:
    def __init__(self, run_dir, data_dir, output, task_idx, rollout_idx, device, max_steps, use_ema=True):
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.data_dir = data_dir
        self.output = Path(output).expanduser().resolve()
        self.task_idx = task_idx
        self.rollout_idx = rollout_idx
        self.device = torch.device(device)
        self.max_steps = max_steps
        self.img_h = 224
        self.img_w = 224
        self.camera_name = "agentview"

        self.cfg = OmegaConf.load(self.run_dir / ".hydra" / "config.yaml")
        self.transforms = hydra.utils.instantiate(self.cfg.datamodule.transforms.val)
        self.use_ema = use_ema
        self.model = self._load_model(dtype=torch.float32, use_ema=use_ema)

        self.benchmark_name = self.cfg.libero_benchmark
        self.benchmark_instance = benchmark.get_benchmark_dict()[self.benchmark_name]()
        descriptions = [self.benchmark_instance.get_task(i).language for i in range(self.benchmark_instance.get_num_tasks())]
        task_embs = get_task_embs(self._task_embedding_cfg(), descriptions)
        self.benchmark_instance.set_task_embs(task_embs)

    def _load_model(self, dtype, use_ema):
        ckpt_path = get_checkpoint_i_from_dir(self.run_dir, i=-1)
        self.checkpoint_path = ckpt_path.resolve()
        config = get_config_from_dir(self.run_dir)
        class_name = config.model.pop("_target_")
        if "_recursive_" in config.model:
            del config.model["_recursive_"]
        model_class = load_class(class_name)
        model = model_class.load_from_checkpoint(ckpt_path, map_location="cpu", **config.model)
        if use_ema:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ema = checkpoint.get("callbacks", {}).get("EMA", {}).get("ema_weights")
            if ema is None:
                raise RuntimeError(f"EMA weights are missing from {ckpt_path}")
            load_ema_weights(model, ema)
            print(f"Loaded EMA weights from {ckpt_path}")
        model.freeze()
        model.eval()
        model = model.to(device=self.device, dtype=dtype)
        return model

    def decode_predicted_sketches(self, predicted):
        if predicted is None:
            raise RuntimeError("Model did not expose predicted sketches")
        if predicted.ndim == 2:
            predicted = predicted.unsqueeze(0)
        return self.model.decode_sketch_diagnostics(predicted)

    def decode_predicted_bspline_details(self, predicted):
        if self.model.sketch_representation != "bspline":
            raise ValueError("B-spline details require a B-spline sketch model")
        if predicted is None:
            raise RuntimeError("Model did not expose predicted sketches")
        if predicted.ndim == 2:
            predicted = predicted.unsqueeze(0)
        expected_shape = (self.model.num_sketch_tokens, self.model.sketch_dim)
        if predicted.shape[-2:] != expected_shape:
            raise ValueError(
                f"Normalized coefficients have shape {tuple(predicted.shape[-2:])}, "
                f"expected {expected_shape}"
            )

        span = self.model.sketch_target_max - self.model.sketch_target_min
        generated_coefficients = (
            (predicted + 1.0) * 0.5 * span + self.model.sketch_target_min
        )
        anchor = torch.zeros(
            *generated_coefficients.shape[:-2],
            1,
            generated_coefficients.shape[-1],
            dtype=generated_coefficients.dtype,
            device=generated_coefficients.device,
        )
        control_points = torch.cat([anchor, generated_coefficients], dim=-2)
        path = torch.einsum("pm,...md->...pd", self.model.sketch_bspline_basis, control_points)

        degree = int(self.cfg.datamodule.sketch_spline_degree)
        knot_vector = clamped_uniform_bspline_knots(control_points.shape[-2], degree)
        knot_phases = np.unique(knot_vector)
        knot_basis = torch.as_tensor(
            clamped_uniform_bspline_basis(control_points.shape[-2], degree, knot_phases),
            dtype=control_points.dtype,
            device=control_points.device,
        )
        knot_path = torch.einsum("pm,...md->...pd", knot_basis, control_points)
        return {
            "normalized_coefficients": predicted,
            "generated_coefficients": generated_coefficients,
            "control_points": control_points,
            "path": path,
            "degree": degree,
            "knot_vector": knot_vector,
            "knot_phases": knot_phases,
            "knot_path": knot_path,
        }

    def _task_embedding_cfg(self):
        return OmegaConf.create({
            "task_embedding_format": "clip",
            "data": {"max_word_len": 25},
            "policy": {"language_encoder": {"network_kwargs": {}}},
        })

    def _make_env(self, task, use_camera_obs=True):
        env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=self.img_h,
            camera_widths=self.img_w,
            use_camera_obs=use_camera_obs,
        )
        env.env.sim.model.vis.global_.offwidth = 1280
        env.env.sim.model.vis.global_.offheight = 1280
        return env

    def _process_obs(self, obs, task_emb, language):
        data = {
            "rgb_obs": {
                "rgb_static": obs["agentview_image"],
                "rgb_gripper": obs["robot0_eye_in_hand_image"],
            },
            "robot_obs": np.concatenate([obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]], axis=-1),
            "gripper_states": obs["robot0_gripper_qpos"],
            "depth_obs": {},
        }

        for key, transforms in self.transforms.items():
            image = data["rgb_obs"][key]
            if image.ndim == 3:
                image = np.expand_dims(image, axis=0)
            tensor = torch.from_numpy(image).byte().permute(0, 3, 1, 2)
            for transform in transforms:
                tensor = transform(tensor)
            data["rgb_obs"][key] = tensor.unsqueeze(0).to(self.device)

        data["robot_obs"] = torch.from_numpy(data["robot_obs"]).float().unsqueeze(0).to(self.device)
        goal = {"lang_text": language, "lang": task_emb}
        return data, goal

    def _find_eef_site_name(self, env):
        preferred = [
            "gripper0_grip_site",
            "robot0_grip_site",
            "eef_site",
            "right_hand",
        ]
        site_names = list(env.sim.model.site_names)
        for name in preferred:
            if name in site_names:
                return name
        candidates = [name for name in site_names if "grip" in name.lower() or "eef" in name.lower()]
        if not candidates:
            raise RuntimeError(f"Could not find an EEF/gripper site. Available sites: {site_names}")
        return candidates[0]

    def _set_robot_qpos(self, env, joint_qpos, gripper_qpos):
        for idx, value in enumerate(joint_qpos):
            env.sim.data.set_joint_qpos(f"robot0_joint{idx + 1}", float(value))
        gripper_joint_names = [
            name for name in env.sim.model.joint_names
            if "gripper" in name.lower() or "finger" in name.lower()
        ]
        for name, value in zip(gripper_joint_names, gripper_qpos):
            env.sim.data.set_joint_qpos(name, float(value))
        env.sim.forward()

    def _project_sketches(self, env, obs, predicted_sketches, site_name):
        sim_state = copy.deepcopy(env.sim.get_state())
        current = np.concatenate([obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]], axis=-1)
        if predicted_sketches.shape[-1] == obs["robot0_joint_pos"].shape[-1]:
            joint_path = obs["robot0_joint_pos"][None, :] + predicted_sketches
            gripper_path = np.broadcast_to(
                obs["robot0_gripper_qpos"],
                (len(predicted_sketches), len(obs["robot0_gripper_qpos"])),
            )
            absolute_sketches = np.concatenate([joint_path, gripper_path], axis=-1)
        elif predicted_sketches.shape[-1] == current.shape[-1]:
            absolute_sketches = current[None, :] + predicted_sketches
        else:
            raise ValueError(
                f"Predicted path dimension {predicted_sketches.shape[-1]} does not match "
                f"joint dimension {obs['robot0_joint_pos'].shape[-1]} or full state dimension {current.shape[-1]}"
            )
        pixels = []

        try:
            site_id = env.sim.model.site_name2id(site_name)
            world_to_camera = get_camera_transform_matrix(
                env.sim,
                camera_name=self.camera_name,
                camera_height=self.img_h,
                camera_width=self.img_w,
            )
            for sketch in absolute_sketches:
                self._set_robot_qpos(env, sketch[:7], sketch[7:])
                point = env.sim.data.site_xpos[site_id].copy()[None]
                row_col = project_points_from_world_to_camera(
                    point,
                    world_to_camera,
                    self.img_h,
                    self.img_w,
                )[0]
                pixels.append([row_col[1], self.img_h - 1 - row_col[0]])
        finally:
            env.sim.set_state(sim_state)
            env.sim.forward()

        return np.asarray(pixels)

    def _draw_trace(self, frame, pixels, language, success):
        image = frame.copy()
        colors = [
            (255, 64, 64),
            (255, 160, 64),
            (255, 230, 64),
            (64, 220, 120),
            (64, 170, 255),
            (180, 100, 255),
        ]
        valid_points = []
        for idx, pixel in enumerate(pixels):
            x, y = int(round(pixel[0])), int(round(pixel[1]))
            if 0 <= x < self.img_w and 0 <= y < self.img_h:
                color = colors[idx % len(colors)]
                cv2.circle(image, (x, y), 5, color, -1)
                cv2.putText(image, str(idx), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
                valid_points.append((x, y))
        if len(valid_points) > 1:
            cv2.polylines(image, [np.asarray(valid_points, dtype=np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)

        status = "success" if success else "running"
        cv2.putText(image, status, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 80), 1, cv2.LINE_AA)
        cv2.putText(image, language[:72], (6, self.img_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
        return image

    def run(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        task = self.benchmark_instance.get_task(self.task_idx)
        task_emb = self.benchmark_instance.task_embs[self.task_idx]
        env = self._make_env(task)
        site_name = self._find_eef_site_name(env)
        writer = cv2.VideoWriter(
            str(self.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            20.0,
            (self.img_w, self.img_h),
        )

        try:
            init_states = self.benchmark_instance.get_task_init_states(self.task_idx)
            env.reset()
            init_idx = self.rollout_idx % len(init_states)
            obs = env.set_init_state(init_states[init_idx])
            for _ in range(5):
                obs, _, _, _ = env.step(np.zeros(7))

            self.model.reset()
            done = False
            steps = 0
            while steps < self.max_steps and not done:
                data, goal = self._process_obs(obs, task_emb, task.language)
                with torch.inference_mode():
                    action = self.model.step(data, goal).detach().cpu().numpy()
                predicted = getattr(self.model, "_last_predicted_sketches", None)
                if predicted is not None:
                    predicted = self.decode_predicted_sketches(predicted)[0].detach().cpu().numpy()
                    pixels = self._project_sketches(env, obs, predicted, site_name)
                else:
                    pixels = np.zeros((0, 2))
                frame = self._draw_trace(obs["agentview_image"], pixels, task.language, done)
                writer.write(frame)
                obs, _, done, _ = env.step(action)
                steps += 1

            if done:
                frame = self._draw_trace(obs["agentview_image"], pixels, task.language, True)
                for _ in range(20):
                    writer.write(frame)
        finally:
            writer.release()
            env.close()
            gc.collect()

        print(f"Saved sketch trace video to {self.output}")
        print(f"Task {self.task_idx}: {task.language}")
        print(f"EEF site: {site_name}")


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize predicted LIBERO sketch traces in image space for one rollout.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("output/sketch_trace_task0.mp4"))
    parser.add_argument("--task-idx", type=int, default=0)
    parser.add_argument("--rollout-idx", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    seed_everything(0, workers=True)
    args = parse_args()
    visualizer = LiberoSketchVisualizer(
        run_dir=args.run_dir,
        data_dir=args.data_dir,
        output=args.output,
        task_idx=args.task_idx,
        rollout_idx=args.rollout_idx,
        device=args.device,
        max_steps=args.max_steps,
        use_ema=args.use_ema,
    )
    visualizer.run()


if __name__ == "__main__":
    main()
