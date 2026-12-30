#!/usr/bin/env python
import argparse
import copy
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pytorch_lightning import seed_everything
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.visualize_libero_sketches import DEFAULT_DATA_DIR, LiberoSketchVisualizer


SAGE = np.asarray((137, 158, 101), dtype=np.float32)
SAGE_DARK = (94, 112, 65)
ORANGE = np.asarray((105, 147, 218), dtype=np.float32)
ORANGE_DARK = (60, 106, 176)
SKETCH_DATA = np.asarray((241, 244, 242), dtype=np.float32)
ACTION_DATA = (237, 243, 249)
CURRENT_COLOR = tuple(int(value) for value in SKETCH_DATA)
JOINT_DOT_COLOR = CURRENT_COLOR
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
_FONT_CACHE = {}


def load_font(size, bold=False):
    key = (int(size), bold)
    if key not in _FONT_CACHE:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        _FONT_CACHE[key] = ImageFont.truetype(str(FONT_DIR / name), key[0])
    return _FONT_CACHE[key]


def pil_color(bgr, alpha=255):
    values = [int(value) for value in np.asarray(bgr).tolist()]
    return (values[2], values[1], values[0], alpha)


def smoothstep(t):
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def clamped_uniform_knots(num_control_points, degree=3):
    interior = np.linspace(0.0, 1.0, num_control_points - degree + 1, dtype=np.float64)[1:-1]
    return np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])


def active_control_indices(knot_vector, u, degree=3):
    knots = np.asarray(knot_vector, dtype=np.float64)
    num_controls = len(knots) - degree - 1
    span = int(np.searchsorted(knots, np.clip(u, 0.0, 1.0), side="right")) - 1
    span = min(max(span, degree), num_controls - 1)
    return list(range(span - degree, span + 1))


def open_video_writer(path, fps, size):
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Could not open a video writer for {path}")


def lerp_color(start, end, value):
    value = float(np.clip(value, 0, 1))
    return tuple(int(v) for v in ((1 - value) * start + value * end))


def sketch_sage_at(_value):
    return tuple(int(value) for value in SAGE)


def action_orange_at(_value):
    return tuple(int(value) for value in ORANGE)


def in_bounds(point, width, height):
    return 0 <= point[0] < width and 0 <= point[1] < height


def relative_path_to_configs(joint_qpos, gripper_qpos, relative_path):
    joint_qpos = np.asarray(joint_qpos)
    gripper_qpos = np.asarray(gripper_qpos)
    relative_path = np.asarray(relative_path)
    current = np.concatenate([joint_qpos, gripper_qpos], axis=-1)
    if relative_path.ndim != 2:
        raise ValueError(f"Expected a 2D relative path, got {relative_path.shape}")
    if relative_path.shape[-1] == joint_qpos.shape[-1]:
        joints = joint_qpos[None, :] + relative_path
        gripper = np.broadcast_to(gripper_qpos, (len(relative_path), len(gripper_qpos)))
        future = np.concatenate([joints, gripper], axis=-1)
    elif relative_path.shape[-1] == current.shape[-1]:
        future = current[None, :] + relative_path
    else:
        raise ValueError(
            f"Path dimension {relative_path.shape[-1]} does not match joint dimension "
            f"{joint_qpos.shape[-1]} or full state dimension {current.shape[-1]}"
        )
    return np.concatenate([current[None, :], future], axis=0)


def ghost_indices(num_configs, ghost_count):
    if num_configs <= 1 or ghost_count <= 0:
        return np.empty(0, dtype=np.int64)
    count = min(ghost_count, num_configs - 1)
    return np.unique(np.linspace(1, num_configs - 1, count).round().astype(np.int64))


class SketchTraceVideo:
    def __init__(self, args):
        self.args = args
        self.visualizer = LiberoSketchVisualizer(
            run_dir=args.run_dir,
            data_dir=args.data_dir,
            output=args.output,
            task_idx=args.task_idx,
            rollout_idx=args.rollout_idx,
            device=args.device,
            max_steps=args.max_steps,
            use_ema=args.use_ema,
        )
        self.img_h = args.viz_res
        self.img_w = args.viz_res
        self.scale = args.supersample
        self.canvas_h = self.img_h * self.scale
        self.canvas_w = self.img_w * self.scale

    def px(self, value):
        return max(1, int(round(value * self.canvas_w / 224.0)))

    def capture_viz_frame(self, env):
        return np.ascontiguousarray(
            env.sim.render(width=self.img_w, height=self.img_h, camera_name="agentview")
        )

    def gripper_joint_names(self, env):
        return [name for name in env.sim.model.joint_names if "gripper" in name.lower() or "finger" in name.lower()]

    def set_robot_q(self, env, q):
        for idx, value in enumerate(q[:7]):
            env.sim.data.set_joint_qpos(f"robot0_joint{idx + 1}", float(value))
        for name, value in zip(self.gripper_joint_names(env), q[7:]):
            env.sim.data.set_joint_qpos(name, float(value))
        env.sim.forward()

    def chain_names(self, env):
        names = [f"robot0_link{i}" for i in range(8) if f"robot0_link{i}" in env.sim.model.body_names]
        if "robot0_right_hand" in env.sim.model.body_names:
            names.append("robot0_right_hand")
        if "gripper0_grip_site" in env.sim.model.site_names:
            names.append("gripper0_grip_site")
        return names

    def collect_points(self, env, names):
        points = []
        for name in names:
            if name in env.sim.model.body_names:
                points.append(env.sim.data.body_xpos[env.sim.model.body_name2id(name)].copy())
            else:
                points.append(env.sim.data.site_xpos[env.sim.model.site_name2id(name)].copy())
        return np.asarray(points)

    def project(self, env, points_xyz):
        transform = get_camera_transform_matrix(env.sim, "agentview", self.img_h, self.img_w)
        row_col = project_points_from_world_to_camera(points_xyz, transform, self.img_h, self.img_w)
        return np.stack([row_col[:, 1], self.img_h - 1 - row_col[:, 0]], axis=-1).astype(np.float32)

    def projected_configs(self, env, obs, predicted_sketches, sim_state, chain_names):
        configs = relative_path_to_configs(
            obs["robot0_joint_pos"],
            obs["robot0_gripper_qpos"],
            predicted_sketches,
        )
        all_pixels = []
        try:
            for q in configs:
                env.sim.set_state(copy.deepcopy(sim_state))
                env.sim.forward()
                self.set_robot_q(env, q)
                all_pixels.append(self.project(env, self.collect_points(env, chain_names)))
        finally:
            env.sim.set_state(sim_state)
            env.sim.forward()
        return np.stack(all_pixels, axis=0)

    def eef_site_name(self, env):
        for name in ("gripper0_grip_site", "robot0_grip_site", "eef_site"):
            if name in env.sim.model.site_names:
                return name
        raise RuntimeError("Could not find an end-effector site")

    def projected_joint_path(self, env, obs, relative_path, sim_state, site_name):
        configs = relative_path_to_configs(
            obs["robot0_joint_pos"],
            obs["robot0_gripper_qpos"],
            relative_path,
        )[1:]
        site_id = env.sim.model.site_name2id(site_name)
        points = []
        try:
            for q in configs:
                env.sim.set_state(copy.deepcopy(sim_state))
                env.sim.forward()
                self.set_robot_q(env, q)
                points.append(env.sim.data.site_xpos[site_id].copy())
        finally:
            env.sim.set_state(sim_state)
            env.sim.forward()
        return self.project(env, np.asarray(points))

    def projected_action_chunk(self, env, action_env, action_chunk, sim_state, site_name):
        action_chunk = np.asarray(action_chunk)
        if action_chunk.ndim != 2 or action_chunk.shape[-1] != action_env.env.action_dim:
            raise ValueError(
                f"Expected action chunk [time, {action_env.env.action_dim}], got {action_chunk.shape}"
            )
        action_env.sim.set_state(copy.deepcopy(sim_state))
        action_env.sim.forward()
        action_env.env.timestep = env.env.timestep
        action_env.env.cur_time = env.env.cur_time
        action_env.env.done = False
        controller = action_env.env.robots[0].controller
        controller.update(force=True)
        controller.reset_goal()

        site_id = action_env.sim.model.site_name2id(site_name)
        points = [action_env.sim.data.site_xpos[site_id].copy()]
        for action in action_chunk:
            action_env.step(action)
            points.append(action_env.sim.data.site_xpos[site_id].copy())
        return self.project(env, np.asarray(points))

    def draw_skeleton(self, canvas, pixels, color, alpha, thickness, point_radius, draw_endpoint=False):
        pixels = pixels * self.scale
        overlay = canvas.copy()
        points = [tuple(np.round(point).astype(int)) for point in pixels if in_bounds(point, self.canvas_w, self.canvas_h)]
        if len(points) > 1:
            cv2.polylines(overlay, [np.asarray(points, dtype=np.int32)], False, color, thickness * self.scale, cv2.LINE_AA)
        for point in pixels[:-1]:
            if in_bounds(point, self.canvas_w, self.canvas_h):
                center = tuple(np.round(point).astype(int))
                cv2.circle(overlay, center, (point_radius + 1) * self.scale, (45, 40, 35), -1, cv2.LINE_AA)
                cv2.circle(overlay, center, point_radius * self.scale, JOINT_DOT_COLOR, -1, cv2.LINE_AA)
        if draw_endpoint and in_bounds(pixels[-1], self.canvas_w, self.canvas_h):
            cv2.circle(overlay, tuple(np.round(pixels[-1]).astype(int)), 4 * self.scale, color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, dst=canvas)

    def draw_trace(self, canvas, endpoints):
        curve = np.asarray(endpoints, dtype=np.float32) * self.scale
        for idx in range(len(curve) - 1):
            if in_bounds(curve[idx], self.canvas_w, self.canvas_h) or in_bounds(curve[idx + 1], self.canvas_w, self.canvas_h):
                start = tuple(np.round(curve[idx]).astype(int))
                end = tuple(np.round(curve[idx + 1]).astype(int))
                cv2.line(canvas, start, end, (25, 25, 25), 4 * self.scale, cv2.LINE_AA)
                cv2.line(
                    canvas,
                    start,
                    end,
                    sketch_sage_at(idx / max(1, len(curve) - 2)),
                    2 * self.scale,
                    cv2.LINE_AA,
                )

    def overlay_sketches(self, frame_rgb, all_pixels):
        base = cv2.cvtColor(frame_rgb.copy(), cv2.COLOR_RGB2BGR)
        canvas = cv2.resize(base, (self.canvas_w, self.canvas_h), interpolation=cv2.INTER_CUBIC)

        self.draw_skeleton(canvas, all_pixels[0], CURRENT_COLOR, alpha=0.72, thickness=1, point_radius=2, draw_endpoint=True)
        selected_ghosts = ghost_indices(all_pixels.shape[0], getattr(self.args, "ghost_count", 7))
        for idx in reversed(selected_ghosts):
            value = (idx - 1) / max(1, all_pixels.shape[0] - 2)
            alpha = 0.32 - 0.08 * value
            self.draw_skeleton(canvas, all_pixels[idx], sketch_sage_at(value), alpha=alpha, thickness=1, point_radius=1)

        endpoints = all_pixels[:, -1]
        self.draw_trace(canvas, endpoints)

        endpoints_scaled = endpoints * self.scale
        if in_bounds(endpoints_scaled[0], self.canvas_w, self.canvas_h):
            cv2.circle(canvas, tuple(np.round(endpoints_scaled[0]).astype(int)), 4 * self.scale, CURRENT_COLOR, -1, cv2.LINE_AA)
        for idx in selected_ghosts:
            endpoint = endpoints_scaled[idx]
            if in_bounds(endpoint, self.canvas_w, self.canvas_h):
                color = sketch_sage_at((idx - 1) / max(1, len(endpoints_scaled) - 2))
                center = tuple(np.round(endpoint).astype(int))
                cv2.circle(canvas, center, 3 * self.scale, (25, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(canvas, center, 2 * self.scale, color, -1, cv2.LINE_AA)

        final_endpoint = endpoints_scaled[-1]
        if in_bounds(final_endpoint, self.canvas_w, self.canvas_h):
            center = tuple(np.round(final_endpoint).astype(int))
            cv2.circle(canvas, center, 5 * self.scale, (250, 250, 250), 2 * self.scale, cv2.LINE_AA)
            cv2.circle(canvas, center, 3 * self.scale, sketch_sage_at(1.0), -1, cv2.LINE_AA)

        return cv2.resize(canvas, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)

    def draw_glow_path(self, canvas, pixels, color, core=1.4, glow=4.6, glow_alpha=0.30, core_alpha=0.92):
        points = np.round(np.asarray(pixels, dtype=np.float32) * self.scale).astype(np.int32).reshape(-1, 1, 2)
        if len(points) < 2:
            return
        overlay = canvas.copy()
        cv2.polylines(overlay, [points], False, color, self.px(glow), cv2.LINE_AA)
        cv2.addWeighted(overlay, glow_alpha, canvas, 1 - glow_alpha, 0, dst=canvas)
        overlay = canvas.copy()
        cv2.polylines(overlay, [points], False, color, self.px(core), cv2.LINE_AA)
        cv2.addWeighted(overlay, core_alpha, canvas, 1 - core_alpha, 0, dst=canvas)

    def draw_action_chunk(self, canvas, pixels):
        self.draw_glow_path(canvas, pixels, tuple(int(value) for value in ORANGE), core=1.2, glow=3.6)
        points = np.asarray(pixels, dtype=np.float32) * self.scale
        for point in points[1:]:
            if not in_bounds(point, self.canvas_w, self.canvas_h):
                continue
            center = tuple(np.round(point).astype(int))
            cv2.circle(canvas, center, self.px(1.8), ORANGE_DARK, -1, cv2.LINE_AA)
            cv2.circle(canvas, center, self.px(1.1), ACTION_DATA, -1, cv2.LINE_AA)

    def draw_control_polygon(self, canvas, control_pixels):
        points = np.round(np.asarray(control_pixels, dtype=np.float32) * self.scale).astype(np.int32).reshape(-1, 1, 2)
        overlay = canvas.copy()
        cv2.polylines(overlay, [points], False, SAGE_DARK, self.px(0.7), cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, dst=canvas)

    def _draw_control_square(self, target, point, outer, inner):
        scaled = point * self.scale
        if not in_bounds(scaled, self.canvas_w, self.canvas_h):
            return
        x, y = np.round(scaled).astype(int)
        outer = self.px(outer)
        inner = self.px(inner)
        cv2.rectangle(target, (x - outer, y - outer), (x + outer, y + outer), SAGE_DARK, -1, cv2.LINE_AA)
        cv2.rectangle(target, (x - inner, y - inner), (x + inner, y + inner), CURRENT_COLOR, -1, cv2.LINE_AA)

    def draw_control_markers(self, canvas, control_pixels, active=None):
        controls = np.asarray(control_pixels, dtype=np.float32)
        active = set(range(len(controls))) if active is None else set(active)
        dimmed = [idx for idx in range(len(controls)) if idx not in active]
        if dimmed:
            overlay = canvas.copy()
            for idx in dimmed:
                self._draw_control_square(overlay, controls[idx], 1.9, 1.1)
            cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, dst=canvas)
        for idx in sorted(active):
            if 0 <= idx < len(controls):
                self._draw_control_square(canvas, controls[idx], 2.5, 1.5)

    def draw_knot_markers(self, canvas, knot_pixels):
        knots = np.asarray(knot_pixels, dtype=np.float32)[1:-1] * self.scale
        overlay = canvas.copy()
        for point in knots:
            if not in_bounds(point, self.canvas_w, self.canvas_h):
                continue
            x, y = np.round(point).astype(int)
            outer = self.px(2.2)
            inner = self.px(1.3)
            cv2.fillConvexPoly(
                overlay,
                np.asarray([(x, y - outer), (x + outer, y), (x, y + outer), (x - outer, y)]),
                CURRENT_COLOR,
                cv2.LINE_AA,
            )
            cv2.fillConvexPoly(
                overlay,
                np.asarray([(x, y - inner), (x + inner, y), (x, y + inner), (x - inner, y)]),
                SAGE_DARK,
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, dst=canvas)

    def draw_endpoint(self, canvas, point, ring_color, fill_color):
        point = np.asarray(point, dtype=np.float32) * self.scale
        if not in_bounds(point, self.canvas_w, self.canvas_h):
            return
        center = tuple(np.round(point).astype(int))
        cv2.circle(canvas, center, self.px(3.3), ring_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, self.px(1.9), fill_color, -1, cv2.LINE_AA)

    def apply_plan_veil(self, canvas, strength=0.22, desaturate=0.35):
        gray = cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        cv2.addWeighted(gray, desaturate, canvas, 1 - desaturate, 0, dst=canvas)
        veil = np.empty_like(canvas)
        veil[...] = SKETCH_DATA.astype(np.uint8)
        cv2.addWeighted(veil, strength, canvas, 1 - strength, 0, dst=canvas)

    def draw_current_marker(self, canvas, point):
        point = np.asarray(point, dtype=np.float32) * self.scale
        if not in_bounds(point, self.canvas_w, self.canvas_h):
            return
        center = tuple(np.round(point).astype(int))
        cv2.circle(canvas, center, self.px(2.6), SAGE_DARK, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, self.px(1.7), CURRENT_COLOR, -1, cv2.LINE_AA)

    def draw_revealed_path(self, canvas, pixels, fraction):
        pixels = np.asarray(pixels, dtype=np.float32)
        count = max(2, int(round(len(pixels) * fraction)))
        segment = pixels[:count]
        self.draw_glow_path(canvas, segment, sketch_sage_at(0))
        head = segment[-1] * self.scale
        if in_bounds(head, self.canvas_w, self.canvas_h):
            center = tuple(np.round(head).astype(int))
            cv2.circle(canvas, center, self.px(2.5), SAGE_DARK, -1, cv2.LINE_AA)
            cv2.circle(canvas, center, self.px(1.6), CURRENT_COLOR, -1, cv2.LINE_AA)

    def draw_flow_path(self, canvas, pixels, progress, window=14):
        self.draw_glow_path(canvas, pixels, sketch_sage_at(0))
        curve = np.asarray(pixels, dtype=np.float32) * self.scale
        head = max(1, min(len(curve) - 1, int(round(progress * (len(curve) - 1)))))
        tail = max(0, head - window)
        for idx in range(tail, head):
            if not (
                in_bounds(curve[idx], self.canvas_w, self.canvas_h)
                or in_bounds(curve[idx + 1], self.canvas_w, self.canvas_h)
            ):
                continue
            start = tuple(np.round(curve[idx]).astype(int))
            end = tuple(np.round(curve[idx + 1]).astype(int))
            strength = (idx - tail + 1) / max(1, head - tail)
            color = lerp_color(SAGE, SKETCH_DATA, 0.15 + 0.85 * strength)
            cv2.line(canvas, start, end, color, self.px(1.6), cv2.LINE_AA)
        head_point = curve[head]
        if in_bounds(head_point, self.canvas_w, self.canvas_h):
            center = tuple(np.round(head_point).astype(int))
            cv2.circle(canvas, center, self.px(2.5), SAGE_DARK, -1, cv2.LINE_AA)
            cv2.circle(canvas, center, self.px(1.6), CURRENT_COLOR, -1, cv2.LINE_AA)

    def render_plan_frames(
        self,
        frame_rgb,
        bspline_pixels,
        control_pixels,
        knot_pixels,
        action_pixels,
        num_frames,
        knot_vector=None,
        degree=3,
    ):
        if num_frames <= 0:
            return []
        if knot_vector is None:
            knot_vector = clamped_uniform_knots(len(control_pixels), degree)
        base = cv2.cvtColor(frame_rgb.copy(), cv2.COLOR_RGB2BGR)
        base = cv2.resize(base, (self.canvas_w, self.canvas_h), interpolation=cv2.INTER_CUBIC)
        self.apply_plan_veil(base)
        reveal_frames = max(1, int(round(num_frames * 0.58)))
        flow_frames = max(1, num_frames - reveal_frames)
        frames = []
        for index in range(num_frames):
            canvas = base.copy()
            self.draw_control_polygon(canvas, control_pixels)
            if index < reveal_frames:
                u = smoothstep((index + 1) / reveal_frames)
                self.draw_revealed_path(canvas, bspline_pixels, u)
            else:
                u = smoothstep((index - reveal_frames + 1) / flow_frames)
                self.draw_flow_path(canvas, bspline_pixels, u)
            self.draw_knot_markers(canvas, knot_pixels)
            self.draw_action_chunk(canvas, action_pixels)
            self.draw_current_marker(canvas, bspline_pixels[0])
            if index >= reveal_frames:
                self.draw_endpoint(canvas, bspline_pixels[-1], sketch_sage_at(1.0), CURRENT_COLOR)
            self.draw_endpoint(canvas, action_pixels[-1], action_orange_at(1.0), ACTION_DATA)
            self.draw_control_markers(
                canvas, control_pixels, active=active_control_indices(knot_vector, u, degree)
            )
            frames.append(cv2.resize(canvas, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA))
        return frames

    def overlay_paths(self, frame_rgb, bspline_pixels, control_pixels, knot_pixels, action_pixels):
        base = cv2.cvtColor(frame_rgb.copy(), cv2.COLOR_RGB2BGR)
        canvas = cv2.resize(base, (self.canvas_w, self.canvas_h), interpolation=cv2.INTER_CUBIC)
        self.draw_glow_path(canvas, bspline_pixels, sketch_sage_at(0))
        self.draw_action_chunk(canvas, action_pixels)

        self.draw_current_marker(canvas, bspline_pixels[0])
        self.draw_endpoint(canvas, bspline_pixels[-1], sketch_sage_at(1.0), CURRENT_COLOR)
        self.draw_endpoint(canvas, action_pixels[-1], action_orange_at(1.0), ACTION_DATA)
        return cv2.resize(canvas, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)

    def _chip(self, draw, origin, text, font, chip_fill, text_fill):
        pad_x = round(0.65 * font.size)
        pad_y = round(0.45 * font.size)
        bbox = draw.textbbox((0, 0), text, font=font)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        rect = (origin[0], origin[1], origin[0] + width + 2 * pad_x, origin[1] + height + 2 * pad_y)
        draw.rounded_rectangle(rect, radius=round(0.55 * font.size), fill=chip_fill)
        draw.text((origin[0] + pad_x - bbox[0], origin[1] + pad_y - bbox[1]), text, font=font, fill=text_fill)
        return rect

    def _legend_chip(self, draw, entries, font, chip_fill, text_fill, margin):
        pad = round(0.6 * font.size)
        glyph_w = round(2.0 * font.size)
        gap = round(0.55 * font.size)
        row_h = round(1.55 * font.size)
        text_w = max(draw.textbbox((0, 0), label, font=font)[2] for _, _, label in entries)
        width = pad * 2 + glyph_w + gap + text_w
        height = pad * 2 + row_h * len(entries)
        x0 = self.img_w - margin - width
        y0 = margin
        draw.rounded_rectangle((x0, y0, x0 + width, y0 + height), radius=round(0.55 * font.size), fill=chip_fill)
        for row, (glyph, color, label) in enumerate(entries):
            cy = y0 + pad + row * row_h + row_h // 2
            gx0 = x0 + pad
            gx1 = gx0 + glyph_w
            cx = (gx0 + gx1) / 2
            if glyph == "line":
                draw.line((gx0, cy, gx1, cy), fill=color, width=max(2, round(0.22 * font.size)))
            elif glyph == "dots":
                r = max(2, round(0.17 * font.size))
                for dot_x in np.linspace(gx0 + r, gx1 - r, 3):
                    draw.ellipse((dot_x - r, cy - r, dot_x + r, cy + r), fill=color)
            elif glyph == "square":
                r = max(2, round(0.3 * font.size))
                draw.rectangle(
                    (cx - r, cy - r, cx + r, cy + r),
                    fill=pil_color(CURRENT_COLOR),
                    outline=color,
                    width=max(1, round(0.1 * font.size)),
                )
            else:
                r = max(3, round(0.36 * font.size))
                draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=color)
            bbox = draw.textbbox((0, 0), label, font=font)
            draw.text(
                (gx1 + gap, cy - (bbox[3] - bbox[1]) / 2 - bbox[1]),
                label,
                font=font,
                fill=text_fill,
            )

    def _status_chip(self, draw, label, accent, font, chip_fill, text_fill, margin):
        pad_x = round(0.65 * font.size)
        pad_y = round(0.45 * font.size)
        dot_r = max(2, round(0.26 * font.size))
        gap = round(0.5 * font.size)
        bbox = draw.textbbox((0, 0), label, font=font)
        width = bbox[2] - bbox[0] + 2 * pad_x + dot_r * 2 + gap
        height = bbox[3] - bbox[1] + 2 * pad_y
        x0 = margin
        y1 = self.img_h - margin
        y0 = y1 - height
        draw.rounded_rectangle((x0, y0, x0 + width, y1), radius=round(0.55 * font.size), fill=chip_fill)
        cy = (y0 + y1) / 2
        draw.ellipse((x0 + pad_x, cy - dot_r, x0 + pad_x + 2 * dot_r, cy + dot_r), fill=accent)
        draw.text(
            (x0 + pad_x + 2 * dot_r + gap - bbox[0], y0 + pad_y - bbox[1]),
            label,
            font=font,
            fill=text_fill,
        )

    def annotate_status(self, frame_bgr, task_idx, rollout_idx, step, outcome=None, planning=False):
        ui = self.img_w / 512.0
        base = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        margin = max(4, round(12 * ui))
        chip_fill = (16, 20, 18, 148)
        text_fill = pil_color(SKETCH_DATA)

        title_font = load_font(max(9, round(14 * ui)), bold=True)
        title = (
            f"{self.args.model_label}  \u00b7  Task {task_idx:02d}  \u00b7  "
            f"Demo {rollout_idx + 1:02d}  \u00b7  Step {step:03d}"
        )
        self._chip(draw, (margin, margin), title, title_font, chip_fill, text_fill)

        legend_font = load_font(max(8, round(11.5 * ui)))
        entries = [
            ("line", pil_color(SAGE), "sketch B(u)"),
            ("dots", pil_color(ORANGE), "action chunk"),
        ]
        if planning:
            entries.append(("square", pil_color(SAGE_DARK), "control points"))
            entries.append(("diamond", pil_color(SAGE_DARK), "knots"))
        self._legend_chip(draw, entries, legend_font, chip_fill, text_fill, margin)

        status_font = load_font(max(8, round(11.5 * ui)), bold=True)
        if planning:
            self._status_chip(draw, "PLANNING", pil_color(SAGE), status_font, chip_fill, text_fill, margin)
        elif outcome is not None:
            accent = pil_color(SAGE) if outcome else (214, 92, 92, 255)
            label = "SUCCESS" if outcome else "FAILURE"
            self._status_chip(draw, label, accent, status_font, chip_fill, text_fill, margin)

        merged = Image.alpha_composite(base, layer).convert("RGB")
        return cv2.cvtColor(np.asarray(merged), cv2.COLOR_RGB2BGR)

    def annotate_replan_frame(self, frame_bgr):
        if not self.args.mark_replan_frames:
            return frame_bgr
        image = frame_bgr.copy()
        radius = max(3, round(5 * self.img_w / 512))
        cv2.circle(image, (self.img_w - 3 * radius, self.img_h - 3 * radius), radius, (0, 180, 255), -1, cv2.LINE_AA)
        return image

    def run(self):
        task = self.visualizer.benchmark_instance.get_task(self.args.task_idx)
        task_emb = self.visualizer.benchmark_instance.task_embs[self.args.task_idx]
        env = self.visualizer._make_env(task)
        action_env = self.visualizer._make_env(task, use_camera_obs=False)
        site_name = self.eef_site_name(env)
        self.args.output.parent.mkdir(parents=True, exist_ok=True)
        writer, video_codec = open_video_writer(self.args.output, self.args.fps, (self.img_w, self.img_h))
        replan_count = 0
        done = False
        steps = 0
        try:
            init_states = self.visualizer.benchmark_instance.get_task_init_states(self.args.task_idx)
            env.reset()
            obs = env.set_init_state(init_states[self.args.rollout_idx % len(init_states)])
            action_env.reset()
            action_env.set_init_state(init_states[self.args.rollout_idx % len(init_states)])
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

                frame_rgb = self.capture_viz_frame(env)
                if will_replan:
                    details = self.visualizer.decode_predicted_bspline_details(
                        self.visualizer.model._last_predicted_sketches
                    )
                    predicted = details["path"][0].detach().cpu().numpy()
                    controls = details["control_points"][0].detach().cpu().numpy()
                    knots = details["knot_path"][0].detach().cpu().numpy()
                    action_chunk = self.visualizer.model.pred_action_seq[0].detach().cpu().numpy()
                    bspline_pixels = self.projected_joint_path(env, obs, predicted, sim_state, site_name)
                    control_pixels = self.projected_joint_path(env, obs, controls, sim_state, site_name)
                    knot_pixels = self.projected_joint_path(env, obs, knots, sim_state, site_name)
                    action_pixels = self.projected_action_chunk(
                        env, action_env, action_chunk, sim_state, site_name
                    )
                    frame_bgr = self.overlay_paths(
                        frame_rgb, bspline_pixels, control_pixels, knot_pixels, action_pixels
                    )
                    last_paths = (bspline_pixels, control_pixels, knot_pixels, action_pixels)
                    for plan_frame in self.render_plan_frames(
                        frame_rgb,
                        bspline_pixels,
                        control_pixels,
                        knot_pixels,
                        action_pixels,
                        self.args.plan_pause_frames,
                        knot_vector=details["knot_vector"],
                        degree=details["degree"],
                    ):
                        writer.write(
                            self.annotate_status(
                                plan_frame,
                                self.args.task_idx,
                                self.args.rollout_idx,
                                steps,
                                planning=True,
                            )
                        )
                    replan_count += 1
                elif self.args.hold_overlay_frames > 0 and last_paths is not None and (steps % self.visualizer.model.multistep) < self.args.hold_overlay_frames:
                    frame_bgr = self.overlay_paths(frame_rgb, *last_paths)
                else:
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                frame_bgr = self.annotate_status(frame_bgr, self.args.task_idx, self.args.rollout_idx, steps)
                writer.write(self.annotate_replan_frame(frame_bgr))
                obs, _, done, _ = env.step(action)
                steps += 1

            if done and self.args.freeze_success_frames > 0:
                final_frame = cv2.cvtColor(self.capture_viz_frame(env), cv2.COLOR_RGB2BGR)
                final_frame = self.annotate_status(
                    final_frame,
                    self.args.task_idx,
                    self.args.rollout_idx,
                    steps,
                    outcome=True,
                )
                for _ in range(self.args.freeze_success_frames):
                    writer.write(final_frame)
        finally:
            writer.release()
            env.close()
            action_env.close()

        print(f"Saved video to {self.args.output}")
        print(f"Video codec: {video_codec}")
        print(f"Task {self.args.task_idx}: {task.language}")
        print(f"Steps: {steps}, success: {done}, replan frames: {replan_count}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run one LIBERO rollout and overlay sketch traces on model replan frames.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("output/sketch_eval_task0_trace.mp4"))
    parser.add_argument("--task-idx", type=int, default=0)
    parser.add_argument("--rollout-idx", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--viz-res", type=int, default=512)
    parser.add_argument("--supersample", type=int, default=2)
    parser.add_argument("--hold-overlay-frames", type=int, default=10)
    parser.add_argument("--plan-pause-frames", type=int, default=24)
    parser.add_argument("--freeze-success-frames", type=int, default=20)
    parser.add_argument("--mark-replan-frames", action="store_true")
    parser.add_argument("--model-label", default="S12")
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    seed_everything(0, workers=True)
    args = parse_args()
    SketchTraceVideo(args).run()


if __name__ == "__main__":
    main()
