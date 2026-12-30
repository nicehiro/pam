from pathlib import Path

import numpy as np
import torch
import zarr
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data._utils.collate import default_collate

from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.dataset.pusht_image_dataset import PushTSketchImageDataset
from diffusion_policy.dataset.pusht_dataset import PushTSketchLowdimDataset
from diffusion_policy.policy.diffusion_transformer_bspline_sketch_image_policy import (
    DiffusionTransformerBSplineSketchImagePolicy,
)
from diffusion_policy.policy.diffusion_transformer_bspline_sketch_lowdim_policy import (
    DiffusionTransformerBSplineSketchLowdimPolicy,
)
from diffusion_policy.env_runner.pusht_image_runner import PushTImageRunner
from diffusion_policy.env_runner.pusht_keypoints_runner import PushTKeypointsRunner


SHAPE_META = {
    "obs": {
        "image": {"shape": [3, 96, 96], "type": "rgb"},
        "agent_pos": {"shape": [2], "type": "low_dim"},
    },
    "action": {"shape": [2]},
}

CONFIG_DIR = Path(__file__).resolve().parents[1] / "diffusion_policy" / "config"
OmegaConf.register_new_resolver("eval", eval, replace=True)


def _load_config(name: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name=name)


def _create_pusht_replay(path: Path) -> Path:
    replay = ReplayBuffer.create_empty_zarr(
        storage=zarr.DirectoryStore(str(path))
    )
    height, width = 96, 96
    y_grid, x_grid = np.mgrid[:height, :width]
    for episode_idx in range(4):
        steps = 20
        phase = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        agent_pos = np.stack(
            [
                128.0 + 40.0 * phase + episode_idx,
                256.0 + 20.0 * np.sin(np.pi * phase),
            ],
            axis=-1,
        )
        state = np.zeros((steps, 5), dtype=np.float32)
        state[:, :2] = agent_pos
        state[:, 2:] = np.stack(
            [200.0 + 10.0 * phase, 300.0 - 5.0 * phase, phase], axis=-1
        )
        action = agent_pos + np.stack(
            [3.0 * np.cos(np.pi * phase), 2.0 * np.sin(2.0 * np.pi * phase)],
            axis=-1,
        )
        keypoint = np.stack(
            [
                np.stack(
                    [
                        state[:, 2] + 4.0 * keypoint_idx,
                        state[:, 3] - 3.0 * keypoint_idx,
                    ],
                    axis=-1,
                )
                for keypoint_idx in range(9)
            ],
            axis=1,
        ).astype(np.float32)
        image = np.empty((steps, height, width, 3), dtype=np.uint8)
        for step in range(steps):
            image[step, ..., 0] = (x_grid + step * 3) % 256
            image[step, ..., 1] = (y_grid + episode_idx * 17) % 256
            image[step, ..., 2] = (x_grid + y_grid + step) % 256
        replay.add_episode(
            {
                "img": image,
                "keypoint": keypoint,
                "state": state,
                "action": action,
            }
        )
    return path


def _make_sketch_policy(
    conditioning: str = "adaln_zero", horizon: int = 16
) -> DiffusionTransformerBSplineSketchImagePolicy:
    scheduler = DDPMScheduler(
        num_train_timesteps=8,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )
    return DiffusionTransformerBSplineSketchImagePolicy(
        shape_meta=SHAPE_META,
        noise_scheduler=scheduler,
        horizon=horizon,
        n_action_steps=8,
        n_obs_steps=2,
        num_inference_steps=2,
        sketch_obs_keys=("agent_pos",),
        sketch_dim=2,
        num_control_points=6,
        spline_degree=3,
        num_path_samples=16,
        crop_shape=None,
        obs_encoder_group_norm=True,
        eval_fixed_crop=True,
        n_layer=1,
        n_cond_layers=0,
        n_head=2,
        n_emb=32,
        p_drop_emb=0.0,
        p_drop_attn=0.0,
        causal_attn=True,
        time_as_cond=True,
        obs_as_cond=True,
        conditioning=conditioning,
    )


def _make_lowdim_sketch_policy():
    scheduler = DDPMScheduler(
        num_train_timesteps=8,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )
    return DiffusionTransformerBSplineSketchLowdimPolicy(
        noise_scheduler=scheduler,
        horizon=16,
        obs_dim=20,
        action_dim=2,
        n_action_steps=8,
        n_obs_steps=2,
        num_inference_steps=2,
        sketch_dim=2,
        num_control_points=6,
        spline_degree=3,
        num_path_samples=16,
        n_layer=1,
        n_cond_layers=0,
        n_head=2,
        n_emb=32,
        p_drop_emb=0.0,
        p_drop_attn=0.0,
        conditioning="adaln_zero",
    )


def test_sketch_training_batch_and_targets(tmp_path):
    dataset = PushTSketchImageDataset(
        zarr_path=str(_create_pusht_replay(tmp_path / "pusht.zarr")),
        horizon=16,
        pad_before=1,
        pad_after=7,
        seed=42,
        val_ratio=0.25,
        max_train_episodes=3,
        n_obs_steps=2,
        num_control_points=6,
        spline_degree=3,
        num_path_samples=16,
    )
    sample = dataset[0]
    anchor = dataset._anchor(0)
    episode_idx = int(
        np.searchsorted(dataset.replay_buffer.episode_ends, anchor, side="right")
    )
    episode_end = int(dataset.replay_buffer.episode_ends[episode_idx])
    np.testing.assert_allclose(sample["sketch_path"][0], np.zeros(2))
    np.testing.assert_allclose(
        sample["sketch_path"][-1],
        dataset.replay_buffer["state"][episode_end - 1, :2]
        - dataset.replay_buffer["state"][anchor, :2],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        sample["obs"]["agent_pos"][dataset.n_obs_steps - 1],
        dataset.replay_buffer["state"][anchor, :2],
    )

    batch = default_collate([dataset[0], dataset[1]])
    policy = _make_sketch_policy()
    policy.set_normalizer(dataset.get_normalizer())
    optimizer = policy.get_optimizer(
        transformer_weight_decay=1e-3,
        obs_encoder_weight_decay=1e-6,
        learning_rate=1e-4,
        betas=(0.9, 0.95),
    )
    loss = policy.compute_loss(batch)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in policy.parameters()
    )
    optimizer.step()


def test_lowdim_sketch_training_batch_and_rollout(tmp_path):
    dataset = PushTSketchLowdimDataset(
        zarr_path=str(_create_pusht_replay(tmp_path / "pusht.zarr")),
        horizon=16,
        pad_before=1,
        pad_after=7,
        seed=42,
        val_ratio=0.25,
        max_train_episodes=3,
        n_obs_steps=2,
        num_control_points=6,
        spline_degree=3,
        num_path_samples=16,
    )
    sample = dataset[0]
    anchor = dataset._anchor(0)
    assert sample["obs"].shape == (16, 20)
    assert sample["sketch_coeff"].shape == (5, 2)
    np.testing.assert_allclose(sample["sketch_path"][0], np.zeros(2))
    np.testing.assert_allclose(
        sample["obs"][dataset.n_obs_steps - 1, -2:],
        dataset.replay_buffer["state"][anchor, :2],
    )

    batch = default_collate([dataset[0], dataset[1]])
    policy = _make_lowdim_sketch_policy()
    policy.set_normalizer(dataset.get_normalizer())
    optimizer = policy.get_optimizer(
        transformer_weight_decay=0.1,
        learning_rate=1e-4,
        betas=(0.9, 0.95),
    )
    loss = policy.compute_loss(batch)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

    policy.eval()
    with torch.no_grad():
        result = policy.predict_action({"obs": batch["obs"][:, :2]})
    assert result["action"].shape == (2, 8, 2)
    assert result["sketch_path"].shape == (2, 16, 2)
    assert torch.isfinite(result["action"]).all()
    assert torch.isfinite(result["sketch_path"]).all()


def test_image_sketch_paperhp_config():
    config = _load_config("train_pusht_sketch_df_ddpm100_paperhp")
    assert config.task.shape_meta.obs.image.shape == [3, 96, 96]
    assert config.policy.sketch_dim == 2
    assert config.policy.num_control_points == 12
    assert config.policy.independent_timesteps is True
    assert config.policy.num_inference_steps == 100
    assert config.training.num_epochs == config.training.lr_num_epochs == 3050


def test_lowdim_sketch_paperhp_config():
    config = _load_config(
        "train_pusht_state_sketch_df_ddpm100_paperhp"
    )
    assert config.task.obs_dim == 20
    assert config.task.dataset.max_train_episodes == 90
    assert config.task.dataset.val_ratio == 0.02
    assert config.horizon == 16
    assert config.n_obs_steps == 2
    assert config.n_action_steps == 8
    assert config.policy.independent_timesteps is True
    assert config.policy.num_inference_steps == 100
    assert config.policy.p_drop_attn == 0.01
    assert config.optimizer.transformer_weight_decay == 0.1
    assert config.dataloader.batch_size == 256
    assert config.training.num_epochs == config.training.lr_num_epochs == 4500
    assert config.training.seed == 42
    assert config.task.env_runner.n_test == 50
    assert config.task.env_runner.n_envs == 10


def test_pusht_runner_supports_installed_gym(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    runner = PushTImageRunner(
        output_dir=str(tmp_path),
        n_train=0,
        n_train_vis=0,
        n_test=1,
        n_test_vis=0,
        n_obs_steps=2,
        n_action_steps=8,
        n_envs=1,
    )
    try:
        observation = runner.env.reset()
        assert observation["image"].shape == (1, 2, 3, 96, 96)
        assert observation["agent_pos"].shape == (1, 2, 2)
    finally:
        runner.env.close()


def test_pusht_keypoints_runner_supports_installed_matplotlib(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    runner = PushTKeypointsRunner(
        output_dir=str(tmp_path),
        n_train=0,
        n_train_vis=0,
        n_test=1,
        n_test_vis=0,
        n_obs_steps=2,
        n_action_steps=8,
        n_envs=1,
    )
    try:
        observation = runner.env.reset()
        assert observation.shape == (1, 2, 40)
    finally:
        runner.env.close()


def test_lowdim_sketch_lead_setter_and_paired_generators(tmp_path):
    import pytest
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler

    dataset = PushTSketchLowdimDataset(
        zarr_path=str(_create_pusht_replay(tmp_path / "pusht.zarr")),
        horizon=16,
        pad_before=1,
        pad_after=7,
        seed=42,
        val_ratio=0.25,
        max_train_episodes=3,
        n_obs_steps=2,
        num_control_points=6,
        spline_degree=3,
        num_path_samples=16,
    )
    policy = _make_lowdim_sketch_policy()
    policy.set_normalizer(dataset.get_normalizer())
    policy.eval()

    policy.sketch_lead = 0.125
    assert policy.sketch_lead == pytest.approx(0.125)
    with pytest.raises(ValueError):
        policy.sketch_lead = 16
    with pytest.raises(ValueError):
        policy.sketch_lead = -0.1

    policy.noise_scheduler = DDIMScheduler(
        num_train_timesteps=8,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
        set_alpha_to_one=True,
        steps_offset=0,
    )
    policy.num_inference_steps = 4
    policy.sketch_lead = 0.25

    batch = default_collate([dataset[0], dataset[1]])
    obs = batch["obs"][:, :2]
    with torch.no_grad():
        batched = policy.predict_action(
            {"obs": obs},
            generator=[
                torch.Generator().manual_seed(101),
                torch.Generator().manual_seed(202),
            ],
        )
        single0 = policy.predict_action(
            {"obs": obs[0:1]},
            generator=[torch.Generator().manual_seed(101)],
        )
        single1 = policy.predict_action(
            {"obs": obs[1:2]},
            generator=[torch.Generator().manual_seed(202)],
        )
    torch.testing.assert_close(batched["action"][0:1], single0["action"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(batched["action"][1:2], single1["action"], rtol=1e-5, atol=1e-5)


def test_workspace_sampling_metrics_report_unscaled_coordinates(tmp_path):
    from diffusion_policy.workspace.train_pam_joint_transformer_workspace import (
        TrainPamJointTransformerWorkspace,
    )

    dataset = PushTSketchLowdimDataset(
        zarr_path=str(_create_pusht_replay(tmp_path / "pusht.zarr")),
        horizon=16,
        pad_before=1,
        pad_after=7,
        seed=42,
        val_ratio=0.25,
        max_train_episodes=3,
        n_obs_steps=2,
        num_control_points=6,
        spline_degree=3,
        num_path_samples=16,
    )
    policy = _make_lowdim_sketch_policy()
    policy.set_normalizer(dataset.get_normalizer())
    batch = default_collate([dataset[0], dataset[1]])
    result = {
        "action_pred": batch["action"].clone(),
        "sketch_coeff_normalized": policy.normalizer["plan"].normalize(batch["sketch_coeff"]),
        "sketch_path_relative": batch["sketch_path"] + torch.tensor([3.0, 4.0]),
    }
    metrics = TrainPamJointTransformerWorkspace._sampling_metrics(policy, batch, result)
    assert "train_sketch_joint_rmse_deg" not in metrics
    assert "train_sketch_endpoint_error_deg" not in metrics
    assert np.isclose(metrics["train_sketch_path_rmse"], np.sqrt((9.0 + 16.0) / 2.0), atol=1e-5)
    assert np.isclose(metrics["train_sketch_endpoint_error"], 5.0, atol=1e-5)


def test_base_workspace_checkpoint_thread_join_and_output_dir_preservation(tmp_path):
    import dill
    from diffusion_policy.workspace.base_workspace import BaseWorkspace

    class DummyWorkspace(BaseWorkspace):
        include_keys = ("step",)

        def __init__(self, cfg, output_dir=None):
            super().__init__(cfg, output_dir=output_dir)
            self.layer = torch.nn.Linear(2, 2)
            self.step = 7

    ws = DummyWorkspace(OmegaConf.create({"dummy": True}), output_dir=str(tmp_path))
    p1 = ws.save_checkpoint(tag="first", use_thread=True)
    p2 = ws.save_checkpoint(tag="second", use_thread=True)
    ws._saving_thread.join()
    assert Path(p1).is_file() and Path(p2).is_file()

    payload = torch.load(p2, pickle_module=dill)
    payload["pickles"]["_output_dir"] = dill.dumps(None)
    reloaded = DummyWorkspace(OmegaConf.create({"dummy": True}), output_dir=str(tmp_path / "explicit"))
    reloaded.load_payload(payload)
    assert reloaded.output_dir == str(tmp_path / "explicit")
    assert reloaded.step == 7
