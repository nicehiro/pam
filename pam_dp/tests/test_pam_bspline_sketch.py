import copy
import random

import numpy as np
import torch

from diffusion_policy.dataset.bspline_sketch_targets import (
    ConstrainedBSplineProjector,
    anchor_from_sampler_row,
    bspline_basis_matrix,
    precompute_bspline_sketch_targets,
    resample_arc_length,
)
from diffusion_policy.model.diffusion.bspline_sketch_transformer_for_diffusion import (
    BSplineSketchTransformerForDiffusion,
    build_joint_attention_masks,
)
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.workspace.train_pam_joint_transformer_workspace import (
    CheckpointRNGState,
)


def test_nd_cubic_basis_is_partition_of_unity_and_clamped():
    basis = bspline_basis_matrix(
        np.linspace(0.0, 1.0, 101), num_control_points=12, degree=3
    )
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(basis[0], np.eye(12)[0], atol=1e-12)
    np.testing.assert_allclose(basis[-1], np.eye(12)[-1], atol=1e-12)


def test_nd_constrained_fit_preserves_relative_endpoints():
    phase = np.linspace(0.0, 1.0, 37)
    path = np.stack(
        [
            np.sin(phase * np.pi * (axis + 1)) + axis
            for axis in range(12)
        ],
        axis=-1,
    )
    projector = ConstrainedBSplineProjector(12)
    coefficients, target, _ = projector.fit_arc_length(path)
    decoded = projector.decode(coefficients)

    np.testing.assert_array_equal(coefficients[0], np.zeros(12))
    np.testing.assert_allclose(coefficients[-1], path[-1] - path[0], atol=1e-12)
    np.testing.assert_allclose(decoded[0], target[0], atol=1e-12)
    np.testing.assert_allclose(decoded[-1], target[-1], atol=1e-12)


def test_arc_length_target_ignores_dwell_samples():
    path = np.asarray(
        [[0.0, 1.0, 2.0], [1.0, 3.0, 2.0], [4.0, 4.0, 5.0]]
    )
    target, length = resample_arc_length(path)
    dwell_target, dwell_length = resample_arc_length(
        np.repeat(path, [4, 2, 5], axis=0)
    )
    np.testing.assert_allclose(dwell_target, target, atol=1e-12)
    assert dwell_length == length


def test_precomputed_targets_stop_at_episode_boundaries():
    positions = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [100.0, 0.0], [101.0, 0.0]]
    )
    coefficients, paths = precompute_bspline_sketch_targets(
        positions, np.asarray([3, 5]), num_control_points=4
    )
    np.testing.assert_allclose(paths[0, -1], [2.0, 0.0])
    np.testing.assert_allclose(paths[2], 0.0)
    np.testing.assert_allclose(paths[3, -1], [1.0, 0.0])
    np.testing.assert_allclose(coefficients[4], 0.0)


def test_sampler_anchor_matches_last_observation_and_clips_padding():
    episode_ends = np.asarray([5, 10])
    assert anchor_from_sampler_row([0, 5, 1, 6], episode_ends, 2) == 0
    assert anchor_from_sampler_row([2, 10, 0, 8], episode_ends, 2) == 3
    assert anchor_from_sampler_row([5, 10, 1, 6], episode_ends, 2) == 5


def test_joint_attention_masks_preserve_sketch_action_semantics():
    target, memory = build_joint_attention_masks(
        num_sketch_tokens=2, action_horizon=4, n_obs_steps=2
    )
    allowed = torch.isfinite(target)
    memory_allowed = torch.isfinite(memory)
    assert allowed[0].tolist() == [True, False, False, False, False, False]
    assert allowed[1].tolist() == [True, True, False, False, False, False]
    assert allowed[2].tolist() == [False, False, True, False, False, False]
    assert allowed[3].tolist() == [True, True, True, True, False, False]
    assert memory_allowed[0].tolist() == [True, True, True]
    assert memory_allowed[2].tolist() == [True, True, False]
    assert memory_allowed[3].tolist() == [True, True, True]


def test_separate_action_memory_hides_full_observations_from_actions():
    _, memory = build_joint_attention_masks(
        num_sketch_tokens=2, action_horizon=4, n_obs_steps=2,
        include_time_column=False, separate_action_memory=True,
    )
    allowed = torch.isfinite(memory)
    assert allowed.shape == (6, 4)
    assert allowed[0].tolist() == [True, True, False, False]
    assert allowed[1].tolist() == [True, True, False, False]
    assert allowed[2].tolist() == [False, False, True, False]
    assert allowed[3].tolist() == [False, False, True, True]
    assert allowed[5].tolist() == [False, False, True, True]


def test_mixed_dimension_transformer_shapes_and_optimizer_coverage():
    model = BSplineSketchTransformerForDiffusion(
        sketch_dim=12,
        action_dim=14,
        num_sketch_tokens=3,
        action_horizon=4,
        n_obs_steps=2,
        cond_dim=5,
        n_layer=1,
        n_head=2,
        n_emb=16,
        p_drop_emb=0.0,
        p_drop_attn=0.0,
        causal_attn=True,
        time_as_cond=True,
        obs_as_cond=True,
        n_cond_layers=0,
    ).eval()
    sketch, action = model(
        torch.randn(2, 3, 12),
        torch.randn(2, 4, 14),
        torch.tensor([3, 7]),
        torch.randn(2, 2, 5),
    )
    assert sketch.shape == (2, 3, 12)
    assert action.shape == (2, 4, 14)
    groups = model.get_optim_groups()
    grouped = {id(parameter) for group in groups for parameter in group["params"]}
    assert grouped == {id(parameter) for parameter in model.parameters()}


def test_adaln_zero_transformer_zero_init_and_optimizer_coverage():
    kwargs = dict(
        sketch_dim=12,
        action_dim=14,
        num_sketch_tokens=3,
        action_horizon=4,
        n_obs_steps=2,
        cond_dim=5,
        n_layer=1,
        n_head=2,
        n_emb=16,
        p_drop_emb=0.0,
        p_drop_attn=0.0,
        causal_attn=True,
        time_as_cond=True,
        obs_as_cond=True,
        n_cond_layers=0,
        conditioning="adaln_zero",
    )
    model = BSplineSketchTransformerForDiffusion(**kwargs).eval()
    # obs-only memory: no timestep column
    assert model.memory_mask.shape == (7, 2)
    sketch, action = model(
        torch.randn(2, 3, 12),
        torch.randn(2, 4, 14),
        torch.tensor([3, 7]),
        torch.randn(2, 2, 5),
    )
    assert sketch.shape == (2, 3, 12)
    assert action.shape == (2, 4, 14)
    # adaLN-zero: network output is exactly zero at initialization
    assert torch.allclose(sketch, torch.zeros_like(sketch))
    assert torch.allclose(action, torch.zeros_like(action))
    groups = model.get_optim_groups()
    grouped = {id(parameter) for group in groups for parameter in group["params"]}
    assert grouped == {id(parameter) for parameter in model.parameters()}

    # per-group timesteps: sketch and action can sit at different noise levels
    sketch, action = model(
        torch.randn(2, 3, 12),
        torch.randn(2, 4, 14),
        (torch.tensor([1, 2]), torch.tensor([3, 7])),
        torch.randn(2, 2, 5),
    )
    assert sketch.shape == (2, 3, 12)
    assert action.shape == (2, 4, 14)
    assert torch.allclose(sketch, torch.zeros_like(sketch))

    from diffusion_policy.model.diffusion.transformer_for_diffusion import (
        TransformerForDiffusion,
    )

    action_only = TransformerForDiffusion(
        input_dim=14,
        output_dim=14,
        horizon=4,
        n_obs_steps=2,
        cond_dim=5,
        n_layer=1,
        n_head=2,
        n_emb=16,
        p_drop_emb=0.0,
        p_drop_attn=0.0,
        causal_attn=True,
        time_as_cond=True,
        obs_as_cond=True,
        n_cond_layers=0,
        conditioning="adaln_zero",
    ).eval()
    out = action_only(
        torch.randn(2, 4, 14), torch.tensor([3, 7]), torch.randn(2, 2, 5)
    )
    assert out.shape == (2, 4, 14)
    assert torch.allclose(out, torch.zeros_like(out))
    groups = action_only.get_optim_groups()
    grouped = {id(parameter) for group in groups for parameter in group["params"]}
    assert grouped == {id(parameter) for parameter in action_only.parameters()}


def test_checkpoint_rng_and_ema_state_round_trip():
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    rng_state = CheckpointRNGState().state_dict()
    expected = (random.random(), np.random.rand(), torch.rand(4))
    restored = CheckpointRNGState()
    restored.load_state_dict(rng_state)
    assert restored.restore()
    actual = (random.random(), np.random.rand(), torch.rand(4))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    torch.testing.assert_close(actual[2], expected[2])

    model = torch.nn.Linear(2, 2)
    ema = EMAModel(copy.deepcopy(model), power=0.75)
    for _ in range(17):
        ema.step(model)
    resumed = EMAModel(copy.deepcopy(model), power=0.75)
    resumed.load_state_dict(ema.state_dict())
    assert resumed.optimization_step == ema.optimization_step
    assert resumed.decay == ema.decay
