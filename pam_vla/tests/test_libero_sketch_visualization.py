from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from flower.datasets.utils.sketch_targets import clamped_uniform_bspline_basis
from scripts.video_libero_sketch_trace import (
    SketchTraceVideo,
    active_control_indices,
    clamped_uniform_knots,
    relative_path_to_configs,
)
from scripts.visualize_libero_sketches import LiberoSketchVisualizer, load_ema_weights


def test_joint_only_path_holds_gripper_state():
    joint_qpos = np.arange(7, dtype=np.float32)
    gripper_qpos = np.array([-0.02, 0.02], dtype=np.float32)
    relative_path = np.stack([np.zeros(7), np.ones(7)], axis=0)

    configs = relative_path_to_configs(joint_qpos, gripper_qpos, relative_path)

    assert configs.shape == (3, 9)
    np.testing.assert_allclose(configs[0, :7], joint_qpos)
    np.testing.assert_allclose(configs[1, :7], joint_qpos)
    np.testing.assert_allclose(configs[2, :7], joint_qpos + 1)
    np.testing.assert_allclose(configs[:, 7:], np.broadcast_to(gripper_qpos, (3, 2)))


def test_full_state_path_includes_gripper_delta():
    joint_qpos = np.zeros(7, dtype=np.float32)
    gripper_qpos = np.array([-0.02, 0.02], dtype=np.float32)
    relative_path = np.ones((2, 9), dtype=np.float32)

    configs = relative_path_to_configs(joint_qpos, gripper_qpos, relative_path)

    np.testing.assert_allclose(configs[1:, 7:], np.broadcast_to(gripper_qpos + 1, (2, 2)))


def test_ema_loading_includes_buffers():
    model = torch.nn.BatchNorm1d(2)
    ema_weights = [torch.full_like(value, index + 1) for index, value in enumerate(model.state_dict().values())]

    load_ema_weights(model, ema_weights)

    for value, expected in zip(model.state_dict().values(), ema_weights):
        torch.testing.assert_close(value, expected)


def test_decode_predicted_bspline_details_exposes_controls_and_knots():
    visualizer = object.__new__(LiberoSketchVisualizer)
    visualizer.cfg = OmegaConf.create({"datamodule": {"sketch_spline_degree": 3}})
    visualizer.model = SimpleNamespace(
        sketch_representation="bspline",
        num_sketch_tokens=11,
        sketch_dim=7,
        sketch_target_min=torch.zeros(11, 7),
        sketch_target_max=torch.full((11, 7), 2.0),
        sketch_bspline_basis=torch.from_numpy(
            clamped_uniform_bspline_basis(12, 3, np.linspace(0.0, 1.0, 64))
        ).float(),
    )

    details = visualizer.decode_predicted_bspline_details(torch.zeros(1, 11, 7))

    assert details["normalized_coefficients"].shape == (1, 11, 7)
    assert details["generated_coefficients"].shape == (1, 11, 7)
    assert details["control_points"].shape == (1, 12, 7)
    assert details["path"].shape == (1, 64, 7)
    assert details["knot_vector"].shape == (16,)
    assert details["knot_phases"].shape == (10,)
    assert details["knot_path"].shape == (1, 10, 7)
    torch.testing.assert_close(details["control_points"][:, 0], torch.zeros(1, 7))
    torch.testing.assert_close(details["control_points"][:, 1:], torch.ones(1, 11, 7))
    torch.testing.assert_close(details["path"][:, 0], torch.zeros(1, 7))
    torch.testing.assert_close(details["path"][:, -1], torch.ones(1, 7))


def test_render_plan_frames_produces_animated_pause():
    video = object.__new__(SketchTraceVideo)
    video.img_h = 64
    video.img_w = 64
    video.scale = 2
    video.canvas_h = 128
    video.canvas_w = 128

    frame_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    bspline = np.stack([np.linspace(6.0, 58.0, 64), np.linspace(10.0, 52.0, 64)], axis=1)
    controls = np.stack([np.linspace(6.0, 58.0, 12), np.linspace(52.0, 10.0, 12)], axis=1)
    knots = bspline[::7][:10]
    actions = np.stack([np.linspace(6.0, 30.0, 11), np.full(11, 32.0)], axis=1)

    frames = video.render_plan_frames(frame_rgb, bspline, controls, knots, actions, 12)

    assert len(frames) == 12
    assert all(frame.shape == (64, 64, 3) for frame in frames)
    assert any(not np.array_equal(frames[0], frame) for frame in frames[1:])
    assert any(not np.array_equal(frames[6], frame) for frame in frames[7:])
    assert video.render_plan_frames(frame_rgb, bspline, controls, knots, actions, 0) == []


def test_active_control_indices_follow_local_support():
    knots = clamped_uniform_knots(12, 3)

    np.testing.assert_allclose(knots[:4], 0.0)
    np.testing.assert_allclose(knots[-4:], 1.0)
    np.testing.assert_allclose(knots[4:-4], np.arange(1, 9) / 9)
    assert active_control_indices(knots, 0.0) == [0, 1, 2, 3]
    assert active_control_indices(knots, 0.5) == [4, 5, 6, 7]
    assert active_control_indices(knots, 1.0) == [8, 9, 10, 11]
