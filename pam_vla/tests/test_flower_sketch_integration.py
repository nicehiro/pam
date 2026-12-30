from pathlib import Path
from types import MethodType
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from flower.models.flower import FLOWERVLA


def bare_model(**attributes):
    model = FLOWERVLA.__new__(FLOWERVLA)
    torch.nn.Module.__init__(model)
    model.dtype_anchor = torch.nn.Parameter(torch.zeros(()))
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


def test_prompt_snapshot_refreshes_only_on_weight_load():
    tokenizer = MagicMock()
    tokenizer.__len__.return_value = 4
    tokenizer.convert_tokens_to_ids.return_value = 3
    vlm = torch.nn.Module()
    vlm.embedding = torch.nn.Embedding(4, 8)
    vlm.resize_token_embeddings = MagicMock()
    vlm.get_input_embeddings = lambda: vlm.embedding
    model = bare_model(vlm=vlm, tokenizer=tokenizer)
    model._setup_prompt("<Flow>")

    assert "prompt_embeds" not in model.state_dict()
    assert not model.prompt_embeds.requires_grad
    assert model.prompt_embeds.shape == (1, 1, 8)
    initial = model.prompt_embeds.clone()
    torch.testing.assert_close(initial[0, 0], vlm.embedding.weight[3])
    with torch.no_grad():
        vlm.embedding.weight[3].add_(1)
    torch.testing.assert_close(model.prompt_embeds, initial)

    for value in (2.0, -1.0):
        state = model.state_dict()
        state["vlm.embedding.weight"] = torch.full_like(vlm.embedding.weight, value)
        model.load_state_dict(state, strict=True)
        torch.testing.assert_close(model.prompt_embeds, torch.full_like(initial, value))
        assert not model.prompt_embeds.requires_grad


def register_diagnostic_buffers(model, num_tokens, sketch_dim, num_samples):
    model.register_buffer("sketch_target_min", torch.zeros(num_tokens, sketch_dim))
    model.register_buffer("sketch_target_max", torch.zeros(num_tokens, sketch_dim))
    model.register_buffer("sketch_bspline_basis", torch.zeros(num_samples, num_tokens + 1))
    model.register_buffer("sketch_bspline_phases", torch.zeros(num_samples))
    model.register_buffer("sketch_diagnostics_ready", torch.tensor(0, dtype=torch.uint8))


@pytest.mark.parametrize(
    ("name", "overrides", "shape"),
    [
        ("s6", ["datamodule.sketch_representation=bspline", "datamodule.sketch_num_control_points=6", "model.num_sketch_tokens=5", "model.sketch_dim=7"], (5, 7)),
        ("s12", ["datamodule.sketch_representation=bspline", "datamodule.sketch_num_control_points=12", "model.num_sketch_tokens=11", "model.sketch_dim=7"], (11, 7)),
        ("p11", ["datamodule.sketch_representation=arc_phase_points", "datamodule.sketch_num_tokens=11", "model.num_sketch_tokens=11", "model.sketch_dim=7"], (11, 7)),
        ("f11", ["datamodule.sketch_representation=uniform_time_points", "datamodule.sketch_num_tokens=11", "model.num_sketch_tokens=11", "model.sketch_dim=7"], (11, 7)),
    ],
)
def test_variant_configs_compose_with_expected_shapes(name, overrides, shape):
    del name
    GlobalHydra.instance().clear()
    config_dir = str((Path(__file__).parents[1] / "conf").resolve())
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(
            config_name="config_libero",
            overrides=overrides,
        )
    GlobalHydra.instance().clear()
    assert (cfg.model.num_sketch_tokens, cfg.model.sketch_dim) == shape
    assert cfg.model.sketch_representation == cfg.datamodule.sketch_representation


def test_causal_attention_directionality_for_mixed_token_counts():
    for num_sketches in (5, 11):
        model = bare_model(sketch_attn_mode="causal", sketch_bidirectional_attn=False)
        mask = FLOWERVLA._build_sketch_attention_mask(model, num_sketches, 10)
        assert mask.shape == (num_sketches + 10, num_sketches + 10)
        assert mask[:num_sketches, num_sketches:].all()
        assert not mask[num_sketches:, :num_sketches].any()
        assert mask[0, 1]
        assert not mask[1, 0]
        assert mask[num_sketches, num_sketches + 1]
        assert not mask[num_sketches + 1, num_sketches]


def test_random_all_samples_independent_action_and_sketch_token_times():
    model = bare_model(
        sampling_type="uniform",
        sketch_flow_mode="front",
        sketch_train_timestep_mode="random_all",
        sketch_shared_timestep_prob=0.0,
    )
    torch.manual_seed(4)
    action_times, sketch_times = FLOWERVLA._sample_action_sketch_timesteps(
        model,
        batch_size=32,
        num_sketches=11,
        num_actions=10,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert action_times.shape == (32, 10)
    assert sketch_times.shape == (32, 11)
    assert torch.unique(action_times[0]).numel() > 1
    assert torch.unique(sketch_times[0]).numel() > 1
    assert not torch.equal(action_times[:, :10], sketch_times[:, :10])


def test_group_shared_uses_one_sketch_time_and_independent_action_times():
    model = bare_model(
        sampling_type="uniform",
        sketch_flow_mode="front",
        sketch_train_timestep_mode="group_shared",
        sketch_shared_timestep_prob=0.0,
    )
    torch.manual_seed(4)
    action_times, sketch_times = FLOWERVLA._sample_action_sketch_timesteps(
        model,
        batch_size=32,
        num_sketches=11,
        num_actions=10,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert action_times.shape == (32, 10)
    assert sketch_times.shape == (32, 11)
    assert torch.unique(action_times[0]).numel() > 1
    assert torch.unique(sketch_times[0]).numel() == 1
    assert not torch.equal(action_times[:, 0], sketch_times[:, 0])


def configure_flow_stub(num_tokens):
    model = bare_model(
        use_sketches=True,
        num_sketch_tokens=num_tokens,
        sketch_dim=7,
        sampling_type="uniform",
        sketch_flow_mode="front",
        sketch_train_timestep_mode="random_all",
        sketch_shared_timestep_prob=0.0,
        sketch_front_group_lead=0.1,
        sketch_front_sketch_lead=0.05,
        sketch_front_action_lead=0.05,
        action_loss_weight=1.0,
        sketch_loss_weight=0.2,
        sketch_path_loss_weight=0.0,
        num_sampling_steps=4,
        profiler=None,
    )

    def zero_velocity(self, actions, action_t, cond, sketch_z=None, sketch_t=None, **kwargs):
        del action_t, cond, sketch_t, kwargs
        return torch.zeros_like(actions), torch.zeros_like(sketch_z)

    model.dit_forward = MethodType(zero_velocity, model)
    model._prepare_dit_cond = MethodType(lambda self, cond: cond, model)
    return model


@pytest.mark.parametrize("num_tokens", [5, 11])
def test_joint_flow_loss_and_sampling_support_mixed_token_counts(num_tokens):
    model = configure_flow_stub(num_tokens)
    actions = torch.randn(2, 10, 7, requires_grad=True)
    targets = torch.randn(2, num_tokens, 7, requires_grad=True)
    loss, losses = FLOWERVLA.rf_loss(model, {}, actions, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert set(("action_loss", "sketch_loss")) <= losses.keys()
    assert actions.grad is not None
    assert targets.grad is not None

    sampled_actions, sampled_sketches = FLOWERVLA.sample_actions(
        model,
        torch.randn(2, 10, 7),
        {},
        inference=True,
    )
    assert sampled_actions.shape == (2, 10, 7)
    assert sampled_sketches.shape == (2, num_tokens, 7)

    with pytest.raises(ValueError, match="expected"):
        FLOWERVLA.rf_loss(model, {}, actions.detach(), torch.randn(2, num_tokens + 1, 7))


def test_pam_libero10_uses_lead_aligned_stream_times():
    config_dir = str((Path(__file__).parents[1] / "conf").resolve())
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(config_name="pam_libero10")
    assert cfg.libero_benchmark == "libero_10"
    assert not cfg.model.load_pretrained and cfg.resume_from_checkpoint is None
    assert cfg.model.sketch_representation == "bspline"
    assert cfg.model.num_sketch_tokens == cfg.datamodule.sketch_num_control_points - 1 == 11
    assert cfg.model.sketch_dim == 7
    assert cfg.model.num_sampling_steps == 12
    assert cfg.model.sketch_lead_fraction == 0.125
    assert cfg.model.sketch_flow_mode == "sketch_lead"
    assert cfg.model.sketch_train_timestep_mode == "lead_aligned"
    assert cfg.model.sketch_shared_timestep_prob == 0
    assert cfg.model.sketch_path_loss_weight == pytest.approx(0.2)
    assert cfg.model.sampling_type == "uniform"
    assert cfg.model.dit_lr_scale == pytest.approx(5.0)
    assert cfg.model.use_proprio_input is True
    assert cfg.model.proprio_noise_std == pytest.approx(0.0)
    assert cfg.callbacks.rollout_lh.rollout_freq == 5
    assert cfg.batch_size == 16
    assert cfg.model.lr_scheduler.lr_scheduler.total_steps == 40000
    assert cfg.model.lr_scheduler.lr_scheduler.final_lr_scale == pytest.approx(0.05)
    model = bare_model(
        sampling_type=cfg.model.sampling_type,
        sketch_flow_mode=cfg.model.sketch_flow_mode,
        sketch_train_timestep_mode=cfg.model.sketch_train_timestep_mode,
        sketch_shared_timestep_prob=cfg.model.sketch_shared_timestep_prob,
        sketch_lead_fraction=cfg.model.sketch_lead_fraction,
    )
    action, sketch = model._sample_action_sketch_timesteps(64, 11, 10, torch.device("cpu"), torch.float32)
    assert action.shape == sketch.shape == (64,)
    assert not torch.equal(action, sketch)
    assert torch.all(sketch <= action)
    assert (action < 0.1).sum().item() >= 5


@pytest.mark.parametrize("steps,fraction,lead", [(8, 0, 0), (8, 0.125, 1), (12, 0.125, 2), (16, 0.125, 2), (8, 1, 8)])
def test_staggered_flow_preserves_both_update_budgets(steps, fraction, lead):
    model = configure_flow_stub(11)
    model.sketch_flow_mode = "sketch_lead"
    model.sketch_lead_fraction = fraction
    model.num_sampling_steps = steps
    calls = []

    def velocity(actions, action_t, cond, *, sketch_z, sketch_t, precomputed):
        calls.append((actions.clone(), action_t, sketch_z.clone(), sketch_t))
        return torch.full_like(actions, 0.5), torch.full_like(sketch_z, 0.25)

    model.dit_forward = velocity
    actions, sketch = model.sample_actions(torch.zeros(2, 10, 7), {}, inference=True)
    assert len(calls) == steps + lead
    initial = calls[0][2]
    for i, (a, ta, s, ts) in enumerate(calls):
        action_progress = max(i - lead, 0) / steps
        sketch_progress = min(i, steps) / steps
        torch.testing.assert_close(ta, torch.full_like(ta, 1 - action_progress))
        torch.testing.assert_close(ts, torch.full_like(ts, 1 - sketch_progress))
        torch.testing.assert_close(a, torch.full_like(a, -0.5 * action_progress))
        torch.testing.assert_close(s, initial - 0.25 * sketch_progress)
    torch.testing.assert_close(actions, torch.full_like(actions, -0.5))
    torch.testing.assert_close(sketch, (initial - 0.25).clamp(-1, 1))


def test_one_batch_can_overfit_both_joint_flow_losses():
    num_tokens = 5
    model = configure_flow_stub(num_tokens)
    model.action_velocity = torch.nn.Parameter(torch.zeros(1, 10, 7))
    model.sketch_velocity = torch.nn.Parameter(torch.zeros(1, num_tokens, 7))

    def learned_velocity(self, actions, action_t, cond, sketch_z=None, sketch_t=None, **kwargs):
        del action_t, cond, sketch_t, kwargs
        return self.action_velocity.expand_as(actions), self.sketch_velocity.expand_as(sketch_z)

    model.dit_forward = MethodType(learned_velocity, model)
    actions = torch.linspace(-0.5, 0.5, 70).reshape(1, 10, 7)
    targets = torch.linspace(0.4, -0.4, num_tokens * 7).reshape(1, num_tokens, 7)
    optimizer = torch.optim.Adam([model.action_velocity, model.sketch_velocity], lr=0.1)

    torch.manual_seed(17)
    _, initial = FLOWERVLA.rf_loss(model, {}, actions, targets)
    for _ in range(150):
        optimizer.zero_grad()
        torch.manual_seed(17)
        loss, _ = FLOWERVLA.rf_loss(model, {}, actions, targets)
        loss.backward()
        optimizer.step()
    torch.manual_seed(17)
    _, final = FLOWERVLA.rf_loss(model, {}, actions, targets)
    assert final["action_loss"] < initial["action_loss"] * 1e-4
    assert final["sketch_loss"] < initial["sketch_loss"] * 1e-4


def test_bspline_diagnostics_decode_and_survive_state_dict_reload():
    num_tokens, sketch_dim, num_samples = 5, 7, 9
    model = bare_model(
        sketch_representation="bspline",
        num_sketch_tokens=num_tokens,
        sketch_dim=sketch_dim,
    )
    register_diagnostic_buffers(model, num_tokens, sketch_dim, num_samples)
    phases = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
    basis = np.zeros((num_samples, num_tokens + 1), dtype=np.float32)
    basis[:, 0] = 1.0 - phases
    basis[:, -1] = phases
    diagnostics = {
        "target_min": np.full((num_tokens, sketch_dim), -2.0, dtype=np.float32),
        "target_max": np.full((num_tokens, sketch_dim), 4.0, dtype=np.float32),
        "basis": basis,
        "phases": phases,
    }
    FLOWERVLA.set_sketch_diagnostics(model, diagnostics)
    decoded = FLOWERVLA.decode_sketch_diagnostics(
        model,
        torch.zeros(2, num_tokens, sketch_dim),
    )
    assert decoded.shape == (2, num_samples, sketch_dim)
    assert model.sketch_diagnostics_ready

    restored = bare_model(
        sketch_representation="bspline",
        num_sketch_tokens=num_tokens,
        sketch_dim=sketch_dim,
    )
    register_diagnostic_buffers(restored, num_tokens, sketch_dim, num_samples)
    restored.load_state_dict(model.state_dict())
    assert restored.sketch_diagnostics_ready
    torch.testing.assert_close(
        FLOWERVLA.decode_sketch_diagnostics(restored, torch.zeros(2, num_tokens, sketch_dim)),
        decoded,
    )


def test_decoded_bspline_path_loss_has_gradient_and_enters_joint_loss():
    num_tokens, sketch_dim, num_samples = 5, 7, 9
    model = configure_flow_stub(num_tokens)
    model.sketch_representation = "bspline"
    model.sketch_path_loss_weight = 0.2
    register_diagnostic_buffers(model, num_tokens, sketch_dim, num_samples)
    phases = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
    basis = np.zeros((num_samples, num_tokens + 1), dtype=np.float32)
    basis[:, 0] = 1.0 - phases
    basis[:, -1] = phases
    FLOWERVLA.set_sketch_diagnostics(
        model,
        {
            "target_min": np.full((num_tokens, sketch_dim), -2.0, dtype=np.float32),
            "target_max": np.full((num_tokens, sketch_dim), 4.0, dtype=np.float32),
            "basis": basis,
            "phases": phases,
        },
    )
    targets = torch.zeros(2, num_tokens, sketch_dim)
    estimate = targets.clone().requires_grad_()
    estimate.data[:, -1] = 0.5
    path_loss = FLOWERVLA._decoded_sketch_path_loss(model, estimate, targets)
    path_loss.backward()
    assert path_loss > 0
    assert estimate.grad is not None

    torch.manual_seed(7)
    _, losses = FLOWERVLA.rf_loss(model, {}, torch.randn(2, 10, 7), targets)
    assert losses["sketch_path_loss"] > 0
    assert losses["loss"] == pytest.approx(
        losses["action_loss"]
        + 0.2 * losses["sketch_loss"]
        + 0.2 * losses["sketch_path_loss"]
    )


def test_libero10_v22_sketch_config():
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "conf")):
        cfg = compose(config_name="pam_libero10_v22")
    assert cfg.datamodule.use_sketches and cfg.model.use_sketches
    assert cfg.model.num_sketch_tokens == cfg.datamodule.sketch_num_control_points - 1 == 15
    assert cfg.model.sketch_dim == 7
    assert cfg.model.sketch_loss_weight == pytest.approx(0.3)
    assert cfg.model.sketch_path_loss_weight == 0
    assert cfg.datamodule.action_offset == 1
    assert cfg.datamodule.transforms.train.rgb_static[0].size == 112
    assert cfg.model.lr_scheduler.lr_scheduler.total_steps == 45000


def test_calvin_does_not_require_libero_sketch_targets():
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "conf")):
        cfg = compose(config_name="config_calvin")
    assert cfg.model.use_sketches is False


def test_rollout_forward_reads_observations_and_returns_actions_only():
    model = bare_model(
        profiler=None,
        use_pre_vlm_selection=False,
        act_window_size=10,
        action_dim=7,
        use_sketches=True,
    )
    expected_actions = torch.randn(1, 10, 7)
    predicted_sketches = torch.randn(1, 5, 9)
    captured = {}

    def encode(self, batch):
        captured.update(batch)
        return {"features": torch.zeros(1, 2, 3)}

    def sample(self, noise, features, inference=False):
        del noise, features
        assert inference
        return expected_actions, predicted_sketches

    model.encode_observations = MethodType(encode, model)
    model.sample_actions = MethodType(sample, model)
    obs = {
        "rgb_obs": {
            "rgb_static": torch.zeros(1, 1, 3, 8, 8),
            "rgb_gripper": torch.zeros(1, 1, 3, 8, 8),
        }
    }
    output = FLOWERVLA.forward(model, obs, {"lang_text": "pick up the mug"})
    assert output is expected_actions
    assert model._last_predicted_sketches is predicted_sketches
    assert "sketch_targets" not in captured


def test_cross_attention_precomputed_kv_matches_direct_forward():
    from flower.models.networks.transformers import FlowBlock

    torch.manual_seed(0)
    block = FlowBlock(dim=64, heads=4, attn_pdrop=0.0, resid_pdrop=0.0, mlp_pdrop=0.0, use_cross_attn=True).eval()
    cx = torch.randn(3, 12, 64)
    c = torch.randn(3, 12, 64)
    context = torch.randn(3, 20, 64)
    global_adaln = [torch.randn(3, 12, 64) for _ in range(6)]

    with torch.inference_mode():
        direct = block(cx, c, context=context, global_adaln=global_adaln)
        kv = block.cross_attn.compute_kv(context)
        cached = block(cx, c, context=None, global_adaln=global_adaln, precomputed_kv=kv)

    assert torch.allclose(direct, cached, atol=1e-6)


def test_rollout_forward_supports_batched_observations_with_shared_prompt():
    model = bare_model(
        profiler=None,
        use_pre_vlm_selection=False,
        act_window_size=10,
        action_dim=7,
        use_sketches=False,
    )
    expected_actions = torch.randn(4, 10, 7)
    captured = {}

    def encode(self, batch):
        captured.update(batch)
        return {"features": torch.zeros(4, 2, 3)}

    def sample(self, noise, features, inference=False):
        assert noise.shape == (4, 10, 7)
        assert inference
        return expected_actions

    model.encode_observations = MethodType(encode, model)
    model.sample_actions = MethodType(sample, model)
    obs = {
        "rgb_obs": {
            "rgb_static": torch.zeros(4, 1, 3, 8, 8),
            "rgb_gripper": torch.zeros(4, 1, 3, 8, 8),
        }
    }
    output = FLOWERVLA.forward(model, obs, {"lang_text": "pick up the mug"})
    assert output is expected_actions
    assert captured["lang_text"] == ["pick up the mug"] * 4


def test_differential_lr_groups_and_tristage_scheduler():
    from omegaconf import OmegaConf
    from flower.utils.lr_schedulers.tri_stage_scheduler import TriStageLRScheduler

    model = bare_model(
        dit_lr_scale=5.0,
        optimizer_config=OmegaConf.create({"learning_rate": 2e-5, "transformer_weight_decay": 0.05}),
    )
    model.vlm = torch.nn.Linear(4, 4)
    model.dit = torch.nn.Linear(4, 4)
    groups = FLOWERVLA._get_param_groups(model)
    assert {g["name"] for g in groups} == {"vlm_decay", "vlm_no_decay", "dit_decay", "dit_no_decay"}

    opt = torch.optim.AdamW(groups, lr=2e-5)
    sched = TriStageLRScheduler(
        opt,
        OmegaConf.create({
            "lr_scheduler": {
                "init_lr": 2e-5,
                "init_lr_scale": 0.1,
                "final_lr_scale": 0.05,
                "total_steps": 100,
                "phase_ratio": "(0.1, 0.1, 0.8)",
                "lr": 2e-5,
            }
        }),
    )
    # Warmup -> Hold (peak) -> Final
    for _ in range(15):
        sched.step()
    lrs_peak = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs_peak["vlm_decay"] == pytest.approx(2e-5)
    assert lrs_peak["dit_decay"] == pytest.approx(1e-4)

    for _ in range(95):
        sched.step()
    lrs_final = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs_final["vlm_decay"] == pytest.approx(1e-6)
    assert lrs_final["dit_decay"] == pytest.approx(5e-6)


def test_rollout_forward_forwards_robot_obs_when_proprio_input_enabled():
    model = bare_model(
        profiler=None,
        use_pre_vlm_selection=False,
        use_proprio_input=True,
        act_window_size=10,
        action_dim=7,
        use_sketches=False,
    )
    captured = {}

    def encode(self, batch):
        captured.update(batch)
        return {"features": torch.zeros(3, 2, 3)}

    def sample(self, noise, features, inference=False):
        return torch.zeros(3, 10, 7)

    model.encode_observations = MethodType(encode, model)
    model.sample_actions = MethodType(sample, model)
    obs = {
        "rgb_obs": {
            "rgb_static": torch.zeros(3, 1, 3, 8, 8),
            "rgb_gripper": torch.zeros(3, 1, 3, 8, 8),
        },
        "robot_obs": torch.randn(3, 9),
    }
    FLOWERVLA.forward(model, obs, {"lang_text": "test"})
    assert "robot_obs" in captured
    assert captured["robot_obs"].shape == (3, 1, 9)


def test_proprio_history_extraction_is_strictly_causal_and_matches_rollout_buffer():
    from flower.datasets.libero_data_module import TranslatedSequenceVLDataset
    from flower.rollout.libero_rollout import RolloutLibero

    demo_len = 30
    joints = np.arange(demo_len * 7, dtype=np.float32).reshape(demo_len, 7)
    grippers = (1000.0 + np.arange(demo_len * 2, dtype=np.float32)).reshape(demo_len, 2)
    full_states = np.concatenate([joints, grippers], axis=-1)

    class StubSeqDataset:
        n_demos = 1
        total_num_sequences = demo_len
        pad_frame_stack = True
        n_frame_stack = 1
        _index_to_demo_id = {i: "demo_0" for i in range(demo_len)}
        _demo_id_to_start_indices = {"demo_0": 0}
        _demo_id_to_demo_length = {"demo_0": demo_len}

        def get_dataset_for_ep(self, demo_id, key):
            assert demo_id == "demo_0"
            if key == "obs/joint_states":
                return joints
            if key == "obs/gripper_states":
                return grippers
            raise KeyError(key)

    H, S = 8, 2
    ds = TranslatedSequenceVLDataset(
        StubSeqDataset(),
        task_emb=None,
        task_description="test",
        obs_seq_len=1,
        act_seq_len=10,
        transforms=None,
        proprio_history_len=H,
        proprio_history_stride=S,
    )

    # Check exact timestamps at t=0, t=10, t=20
    np.testing.assert_array_equal(ds._extract_proprio_history(0), full_states[[0] * 8])
    np.testing.assert_array_equal(
        ds._extract_proprio_history(10),
        full_states[[0, 0, 0, 2, 4, 6, 8, 10]],
    )
    np.testing.assert_array_equal(
        ds._extract_proprio_history(20),
        full_states[[6, 8, 10, 12, 14, 16, 18, 20]],
    )

    # Verify strict causality: mutating future frames after t=12 cannot affect output at t=12
    before = ds._extract_proprio_history(12).copy()
    joints[13:] = -999.0
    grippers[13:] = -999.0
    after = ds._extract_proprio_history(12)
    np.testing.assert_array_equal(before, after)

    # Restore clean trajectory and verify RolloutLibero buffer matches training bit-for-bit
    joints[:] = np.arange(demo_len * 7, dtype=np.float32).reshape(demo_len, 7)
    grippers[:] = (1000.0 + np.arange(demo_len * 2, dtype=np.float32)).reshape(demo_len, 2)

    def make_env_obs(t):
        return {
            "robot0_joint_pos": joints[t].copy(),
            "robot0_gripper_qpos": grippers[t].copy(),
        }

    buf_len = (H - 1) * S + 1
    buf = RolloutLibero._init_proprio_buffer([make_env_obs(0), make_env_obs(0)], batch_n=2, buf_len=buf_len)
    for t in range(25):
        np.testing.assert_array_equal(buf[0, ::S, :], ds._extract_proprio_history(t))
        if t < 5:
            # Both envs active
            RolloutLibero._update_proprio_buffer(buf, np.array([0, 1]), [make_env_obs(t + 1), make_env_obs(t + 1)])
        else:
            # Env 1 finishes at t=5; only env 0 keeps stepping
            frozen_env1 = buf[1].copy()
            RolloutLibero._update_proprio_buffer(buf, np.array([0]), [make_env_obs(t + 1)])
            np.testing.assert_array_equal(buf[1], frozen_env1)


def test_multi_frame_proprio_encoder_builds_tokens_and_backpropagates():
    from types import SimpleNamespace
    from flower.models.networks.transformers import RmsNorm

    H, D, P = 8, 16, 9
    model = bare_model(
        _device=torch.device("cpu"),
        use_second_view=False,
        use_pre_vlm_selection=False,
        pre_vlm_selector=None,
        use_proprio_input=True,
        proprio_input_dim=P,
        proprio_noise_std=0.0,
        proprio_history_len=H,
        proprio_history_stride=2,
        act_window_size=10,
        profiler=None,
        _default_action_name="libero",
        _eval_text_cache={},
    )
    model.proprio_input_encoder = torch.nn.Sequential(
        torch.nn.Linear(P * 2, D),
        torch.nn.SiLU(),
        torch.nn.Linear(D, D),
        RmsNorm(D),
    )
    model.proprio_pos_embed = torch.nn.Parameter(torch.randn(1, H, D) * 0.02)
    model.prompt_embeds = torch.nn.Parameter(torch.zeros(1, 1, D), requires_grad=False)
    model.vlm_token_dropout = torch.nn.Identity()
    model.frequency_embedder = lambda x: torch.zeros(x.shape[0], D)

    captured = {}

    class StubEncoder(torch.nn.Module):
        def forward(self, inputs_embeds, attention_mask):
            captured["inputs_embeds_shape"] = tuple(inputs_embeds.shape)
            captured["attention_mask_shape"] = tuple(attention_mask.shape)
            captured["attention_mask_sum"] = int(attention_mask.sum().item())
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class StubVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = StubEncoder()

        def _encode_image(self, img):
            return torch.zeros(img.shape[0], 4, D, dtype=img.dtype, device=img.device)

        def get_encoder(self):
            return self.enc

    model.vlm = StubVLM()
    model.construct_prompts = MethodType(lambda self, batch: batch["lang_text"], model)
    model._get_text_embeddings = MethodType(
        lambda self, texts, device: (
            torch.zeros(len(texts), 3, D, device=device),
            torch.ones(len(texts), 3, device=device, dtype=torch.long),
        ),
        model,
    )
    model.train()

    batch = {
        "rgb_obs": {"rgb_static": torch.zeros(2, 1, 3, 8, 8)},
        "lang_text": ["a", "b"],
        "robot_obs": torch.randn(2, H, P),
    }
    out = FLOWERVLA.encode_observations(model, batch)
    # 4 vision + 8 proprio + 1 task_prompt + 3 text = 16 tokens
    assert captured["inputs_embeds_shape"] == (2, 16, D)
    assert captured["attention_mask_shape"] == (2, 16)
    assert captured["attention_mask_sum"] == 32
    loss = out["features"].pow(2).mean()
    loss.backward()
    assert model.proprio_pos_embed.grad is not None and model.proprio_pos_embed.grad.abs().sum() > 0
    assert model.proprio_input_encoder[0].weight.grad is not None


def test_proprio_history_hydra_config_propagates_to_model():
    GlobalHydra.instance().clear()
    config_dir = str((Path(__file__).parents[1] / "conf").resolve())
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(
            config_name="pam_libero10",
            overrides=["datamodule.proprio_history_len=8", "datamodule.proprio_history_stride=2"],
        )
    GlobalHydra.instance().clear()
    assert cfg.datamodule.proprio_history_len == 8
    assert cfg.datamodule.proprio_history_stride == 2
    assert cfg.model.proprio_history_len == 8
    assert cfg.model.proprio_history_stride == 2


def test_cross_attention_mask_blocks_padded_context_tokens():
    from flower.models.networks.transformers import FlowBlock

    torch.manual_seed(0)
    block = FlowBlock(dim=64, heads=4, attn_pdrop=0.0, resid_pdrop=0.0, mlp_pdrop=0.0, use_cross_attn=True).eval()
    cx = torch.randn(2, 10, 64)
    c = torch.randn(2, 10, 64)
    context = torch.randn(2, 20, 64)
    context_mutated = context.clone()
    context_mutated[0, 12:] = 999.0  # Mutate padded positions for sample 0
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[0, 12:] = False
    global_adaln = [torch.randn(2, 10, 64) for _ in range(6)]

    with torch.inference_mode():
        out1 = block(cx, c, context=context, custom_cross_attn_mask=mask, global_adaln=global_adaln)
        out2 = block(cx, c, context=context_mutated, custom_cross_attn_mask=mask, global_adaln=global_adaln)
        kv = block.cross_attn.compute_kv(context)
        out_cached = block(cx, c, context=None, custom_cross_attn_mask=mask, global_adaln=global_adaln, precomputed_kv=kv)

    assert torch.allclose(out1, out2, atol=1e-6)
    assert torch.allclose(out1, out_cached, atol=1e-6)


def test_summary_proprio_mode_and_history_dropout():
    from types import SimpleNamespace
    from flower.models.networks.transformers import RmsNorm

    H, D, P = 6, 16, 9
    model = bare_model(
        _device=torch.device("cpu"),
        use_second_view=False,
        use_pre_vlm_selection=False,
        pre_vlm_selector=None,
        use_proprio_input=True,
        proprio_input_dim=P,
        proprio_noise_std=0.0,
        proprio_history_len=H,
        proprio_history_stride=2,
        proprio_history_mode="summary",
        proprio_history_dropout=0.0,
        act_window_size=10,
        profiler=None,
        _default_action_name="libero",
        _eval_text_cache={},
    )
    model.proprio_input_encoder = torch.nn.Sequential(
        torch.nn.Linear(P, D), torch.nn.SiLU(), torch.nn.Linear(D, D), RmsNorm(D)
    )
    model.proprio_history_encoder = torch.nn.Sequential(
        torch.nn.Linear((H - 1) * P, D), torch.nn.SiLU(), torch.nn.Linear(D, D), RmsNorm(D)
    )
    model.proprio_pos_embed = torch.nn.Parameter(torch.randn(1, 2, D) * 0.02)
    model.prompt_embeds = torch.nn.Parameter(torch.zeros(1, 1, D), requires_grad=False)
    model.vlm_token_dropout = torch.nn.Identity()
    model.frequency_embedder = lambda x: torch.zeros(x.shape[0], D)

    class StubEncoder(torch.nn.Module):
        def forward(self, inputs_embeds, attention_mask):
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class StubVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = StubEncoder()

        def _encode_image(self, img):
            return torch.zeros(img.shape[0], 4, D, dtype=img.dtype, device=img.device)

        def get_encoder(self):
            return self.enc

    model.vlm = StubVLM()
    model.construct_prompts = MethodType(lambda self, batch: batch["lang_text"], model)
    model._get_text_embeddings = MethodType(
        lambda self, texts, device: (
            torch.zeros(len(texts), 3, D, device=device),
            torch.ones(len(texts), 3, device=device, dtype=torch.long),
        ),
        model,
    )
    model.train()

    robot_obs = torch.randn(2, H, P)
    batch = {
        "rgb_obs": {"rgb_static": torch.zeros(2, 1, 3, 8, 8)},
        "lang_text": ["a", "b"],
        "robot_obs": robot_obs,
    }
    out = FLOWERVLA.encode_observations(model, batch)
    # 4 vision + 2 summary proprio + 1 task_prompt + 3 text = 10 tokens
    assert out["features"].shape == (2, 10, D)
    out["features"].pow(2).mean().backward()
    assert model.proprio_input_encoder[0].weight.grad.abs().sum() > 0
    assert model.proprio_history_encoder[0].weight.grad.abs().sum() > 0
    assert model.proprio_pos_embed.grad.abs().sum() > 0

    # With dropout=1.0 during training, mutating past frames cannot change output
    model.proprio_history_dropout = 1.0
    robot_obs_mutated = robot_obs.clone()
    robot_obs_mutated[:, :-1, :] = 123.0
    with torch.no_grad():
        out_a = FLOWERVLA.encode_observations(model, batch)["features"]
        out_b = FLOWERVLA.encode_observations(
            model, {**batch, "robot_obs": robot_obs_mutated}
        )["features"]
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_vlm_weight_decay_and_shift_pad_override():
    from omegaconf import OmegaConf

    model = bare_model(
        dit_lr_scale=3.0,
        vlm_weight_decay=0.01,
        optimizer_config=OmegaConf.create({"learning_rate": 1.5e-5, "transformer_weight_decay": 0.05}),
    )
    model.vlm = torch.nn.Linear(4, 4)
    model.dit = torch.nn.Linear(4, 4)
    groups = {g["name"]: g for g in FLOWERVLA._get_param_groups(model)}
    assert groups["vlm_decay"]["weight_decay"] == pytest.approx(0.01)
    assert groups["dit_decay"]["weight_decay"] == pytest.approx(0.05)
    assert groups["dit_decay"]["lr"] == pytest.approx(4.5e-5)

    GlobalHydra.instance().clear()
    config_dir = str((Path(__file__).parents[1] / "conf").resolve())
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(config_name="pam_libero10", overrides=["+rgb_static_shift_pad=4"])
    GlobalHydra.instance().clear()
    assert cfg.datamodule.transforms.train.rgb_static[1].pad == 4


def test_img_size_and_render_size_overrides_propagate():
    GlobalHydra.instance().clear()
    config_dir = str((Path(__file__).parents[1] / "conf").resolve())
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(
            config_name="pam_libero10",
            overrides=[
                "+img_size=224",
                "+rgb_static_shift_pad=20",
                "+rgb_gripper_shift_pad=8",
                "callbacks.rollout_lh.render_size=128",
            ],
        )
    GlobalHydra.instance().clear()
    assert cfg.datamodule.transforms.train.rgb_static[0].size == 224
    assert cfg.datamodule.transforms.train.rgb_static[1].pad == 20
    assert cfg.datamodule.transforms.train.rgb_gripper[0].size == 224
    assert cfg.datamodule.transforms.train.rgb_gripper[1].pad == 8
    assert cfg.datamodule.transforms.val.rgb_static[0].size == 224
    assert cfg.datamodule.transforms.val.rgb_gripper[0].size == 224
    assert cfg.callbacks.rollout_lh.render_size == 128


def test_mask_zero_sketch_loss_zeroes_t0_grad_and_handles_all_zero():
    torch.manual_seed(0)
    B, T_a, T_sg, D = 4, 16, 15, 7

    def run_case(t_sg_vals, mask_flag):
        pred_a = torch.zeros(B, T_a, D, requires_grad=True)
        pred_sg = torch.zeros(B, T_sg, D, requires_grad=True)
        model = bare_model(
            use_sketches=True,
            num_sketch_tokens=T_sg,
            sketch_dim=D,
            action_loss_weight=1.0,
            sketch_loss_weight=0.2,
            sketch_path_loss_weight=0.0,
            mask_zero_sketch_loss=mask_flag,
        )
        model.dummy_param = torch.nn.Parameter(torch.zeros(1))
        t_a = torch.tensor([0.1, 0.4, 0.7, 0.9])
        t_sg = torch.tensor(t_sg_vals)
        model._sample_action_sketch_timesteps = MethodType(
            lambda self, bs, n_sg, n_a, device, dtype: (t_a.to(device, dtype), t_sg.to(device, dtype)),
            model,
        )
        model.dit_forward = MethodType(
            lambda self, zt_a, ta, cond, sketch_z=None, sketch_t=None: (pred_a, pred_sg),
            model,
        )
        torch.manual_seed(123)
        actions = torch.ones(B, T_a, D)
        sketches = torch.ones(B, T_sg, D)
        loss, info = FLOWERVLA.rf_loss(model, cond={}, actions=actions, sketch_targets=sketches)
        loss.backward()
        return loss, info, pred_a.grad.clone(), pred_sg.grad.clone()

    _, info_masked, grad_a, grad_sg = run_case([0.0, 0.25, 0.0, 0.6], mask_flag=True)
    assert grad_sg[0].abs().max().item() == 0.0
    assert grad_sg[2].abs().max().item() == 0.0
    assert grad_sg[1].abs().max().item() > 0.0
    assert grad_sg[3].abs().max().item() > 0.0
    # Action loss still trains on all samples including t_sketch == 0
    assert all(grad_a[i].abs().max().item() > 0.0 for i in range(B))
    assert info_masked["sketch_loss"] > 0.0

    # All-zero t_sketch batch must produce finite 0.0 sketch loss and zero gradients without NaN
    loss_zero, info_zero, grad_a0, grad_sg0 = run_case([0.0, 0.0, 0.0, 0.0], mask_flag=True)
    assert torch.isfinite(loss_zero)
    assert info_zero["sketch_loss"] == pytest.approx(0.0)
    assert grad_sg0.abs().max().item() == 0.0
    assert all(grad_a0[i].abs().max().item() > 0.0 for i in range(B))


def test_rollout_model_checkpoint_aligns_with_rollout_epochs_and_v17_config():
    from types import SimpleNamespace
    from unittest.mock import patch
    from flower.rollout.libero_rollout import RolloutLibero, RolloutModelCheckpoint

    rcb = RolloutLibero.__new__(RolloutLibero)
    rcb.skip_epochs = 21
    rcb.rollout_freq = 3

    ckpt_cb = RolloutModelCheckpoint(
        monitor="eval_lh/avg_seq_len",
        mode="max",
        save_top_k=3,
        every_n_epochs=3,
    )
    saved_val_epochs = []
    saved_train_epochs = []

    def fake_super_on_val_end(self, trainer, pl_module):
        assert self._every_n_epochs == 1
        saved_val_epochs.append(pl_module.current_epoch)

    def fake_super_on_train_end(self, trainer, pl_module):
        assert self._every_n_epochs == 1
        saved_train_epochs.append(pl_module.current_epoch)

    trainer = SimpleNamespace(callbacks=[rcb, ckpt_cb])
    with (
        patch("pytorch_lightning.callbacks.ModelCheckpoint.on_validation_end", fake_super_on_val_end),
        patch("pytorch_lightning.callbacks.ModelCheckpoint.on_train_epoch_end", fake_super_on_train_end),
    ):
        for ep in range(40):
            ckpt_cb.on_validation_end(trainer, SimpleNamespace(current_epoch=ep))
            ckpt_cb.on_train_epoch_end(trainer, SimpleNamespace(current_epoch=ep))

    assert saved_val_epochs == [21, 24, 27, 30, 33, 36, 39]
    assert saved_train_epochs == [21, 24, 27, 30, 33, 36, 39]
    assert ckpt_cb._every_n_epochs == 3

    GlobalHydra.instance().clear()
    config_dir = str((Path(__file__).parents[1] / "conf").resolve())
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(
            config_name="pam_libero10",
            overrides=[
                "act_seq_len=16",
                "model.act_window_size=16",
                "multistep=8",
                "model.mask_zero_sketch_loss=true",
                "callbacks.checkpoint.save_top_k=3",
                "callbacks.rollout_lh.rollout_freq=3",
            ],
        )
    GlobalHydra.instance().clear()
    assert cfg.act_seq_len == 16
    assert cfg.model.act_window_size == 16
    assert cfg.model.multistep == 8
    assert cfg.model.mask_zero_sketch_loss is True
    assert cfg.callbacks.checkpoint._target_ == "flower.rollout.libero_rollout.RolloutModelCheckpoint"
    assert cfg.callbacks.checkpoint.save_top_k == 3


def test_action_offset_shifts_targets_and_clamps_episode_boundary():
    import numpy as np
    from flower.datasets.libero_data_module import TranslatedSequenceVLDataset

    class FakeSequenceDataset:
        pad_frame_stack = True
        n_frame_stack = 1
        n_demos = 2
        total_num_sequences = 11

        def __init__(self):
            self._ep_actions = {
                "demo_0": np.arange(100, 106, dtype=np.float32)[:, None] * np.ones((1, 7), dtype=np.float32),
                "demo_1": np.arange(200, 205, dtype=np.float32)[:, None] * np.ones((1, 7), dtype=np.float32),
            }
            self._demo_id_to_start_indices = {"demo_0": 0, "demo_1": 6}
            self._demo_id_to_demo_length = {"demo_0": 6, "demo_1": 5}
            self._index_to_demo_id = {i: ("demo_0" if i < 6 else "demo_1") for i in range(11)}

        def __len__(self):
            return self.total_num_sequences

        def get_dataset_for_ep(self, demo_id, key):
            assert key == "actions"
            return self._ep_actions[demo_id]

        def __getitem__(self, idx):
            demo_id = self._index_to_demo_id[idx]
            start = idx - self._demo_id_to_start_indices[demo_id]
            demo_len = self._demo_id_to_demo_length[demo_id]
            ep_a = self._ep_actions[demo_id]
            inds = np.clip(np.arange(start, start + 4), 0, demo_len - 1)
            return {
                "obs": {
                    "agentview_rgb": np.zeros((4, 8, 8, 3), dtype=np.uint8),
                    "eye_in_hand_rgb": np.zeros((4, 8, 8, 3), dtype=np.uint8),
                    "joint_states": np.zeros((4, 7), dtype=np.float32),
                    "gripper_states": np.zeros((4, 2), dtype=np.float32),
                },
                "actions": ep_a[inds].copy(),
            }

    fake = FakeSequenceDataset()
    ds0 = TranslatedSequenceVLDataset(fake, task_emb=None, task_description="test", obs_seq_len=1, act_seq_len=4, action_offset=0)
    ds1 = TranslatedSequenceVLDataset(fake, task_emb=None, task_description="test", obs_seq_len=1, act_seq_len=4, action_offset=1)

    assert np.allclose(ds0[0]["lang"]["actions"][:, 0], [100, 101, 102, 103])
    assert np.allclose(ds1[0]["lang"]["actions"][:, 0], [101, 102, 103, 104])
    # Tail of demo_0 must clamp to demo_0's last action (105) and never bleed into demo_1 (200)
    assert np.allclose(ds1[4]["lang"]["actions"][:, 0], [105, 105, 105, 105])
    assert np.allclose(ds1[5]["lang"]["actions"][:, 0], [105, 105, 105, 105])
    # Start of demo_1 shifts cleanly within demo_1
    assert np.allclose(ds1[6]["lang"]["actions"][:, 0], [201, 202, 203, 204])

    with pytest.raises(ValueError):
        TranslatedSequenceVLDataset(fake, task_emb=None, task_description="test", action_offset=-1)

    GlobalHydra.instance().clear()
    config_dir = str((Path(__file__).parents[1] / "conf").resolve())
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(
            config_name="pam_libero10",
            overrides=["datamodule.action_offset=1", "multistep=8"],
        )
    GlobalHydra.instance().clear()
    assert cfg.datamodule.action_offset == 1
    assert cfg.model.multistep == 8


def test_eval_runtime_config_and_utils_preserve_proprio_history_len(tmp_path, monkeypatch):
    import importlib.util
    import inspect
    import os
    from flower.evaluation import utils as eval_utils
    from flower.rollout.libero_rollout import RolloutLibero

    src = inspect.getsource(eval_utils.load_mode_from_safetensor)
    assert "'proprio_history_len'" not in src
    assert "eval_seed" in inspect.signature(RolloutLibero.__init__).parameters

    eval_path = Path(__file__).parents[1] / "eval.py"
    spec = importlib.util.spec_from_file_location("pam_vla_eval_test", eval_path)
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "fake_home"))
    monkeypatch.setattr(eval_mod.sys, "prefix", str(tmp_path / "fake_prefix"))

    eval_mod._configure_runtime(repo_dir=Path(__file__).parents[1])
    cfg_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
    cfg_file = cfg_dir / "config.yaml"
    assert cfg_file.is_file()
    content = cfg_file.read_text()
    assert "bddl_files:" in content and "init_states:" in content


def test_eval_load_model_and_transforms_supports_hydra_ckpt_ema(tmp_path):
    import importlib.util

    eval_path = Path(__file__).parents[1] / "eval.py"
    spec = importlib.util.spec_from_file_location("pam_vla_eval_ckpt_test", eval_path)
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    run_dir = tmp_path / "run"
    hydra_dir = run_dir / ".hydra"
    hydra_dir.mkdir(parents=True)
    (hydra_dir / "config.yaml").write_text(
        "img_size: 112\n"
        "logger:\n"
        "  id: ???\n"
        "model:\n"
        "  _target_: torch.nn.Linear\n"
        "  in_features: 4\n"
        "  out_features: 2\n"
        "datamodule:\n"
        "  transforms:\n"
        "    val:\n"
        "      rgb_static:\n"
        "        - _target_: torchvision.transforms.Resize\n"
        "          size: ${oc.select:img_size,112}\n"
    )

    ckpt_path = run_dir / "seed_42" / "saved_models" / "epoch=01_eval_lh" / "avg_seq_len=0.50.ckpt"
    ckpt_path.parent.mkdir(parents=True)
    base_layer = torch.nn.Linear(4, 2)
    raw_sd = {k: torch.zeros_like(v) for k, v in base_layer.state_dict().items()}
    ema_weights = [torch.full_like(v, 3.5) for v in base_layer.state_dict().values()]
    torch.save(
        {"state_dict": raw_sd, "callbacks": {"EMA": {"ema_weights": ema_weights}}},
        ckpt_path,
    )

    model, val_transforms, loaded_path = eval_mod.load_model_and_transforms(ckpt_path)
    assert loaded_path == ckpt_path
    assert torch.allclose(model.weight, torch.full((2, 4), 3.5))
    assert torch.allclose(model.bias, torch.full((2,), 3.5))
    assert val_transforms["rgb_static"][0].size == 112
