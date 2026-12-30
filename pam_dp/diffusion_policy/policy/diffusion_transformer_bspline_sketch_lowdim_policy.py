from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.dataset.bspline_sketch_targets import bspline_basis_matrix
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.bspline_sketch_transformer_for_diffusion import (
    BSplineSketchTransformerForDiffusion,
)
from diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy
from diffusion_policy.policy.diffusion_transformer_bspline_sketch_image_policy import (
    DiffusionTransformerBSplineSketchImagePolicy,
)


class DiffusionTransformerBSplineSketchLowdimPolicy(BaseLowdimPolicy):
    conditional_sample = DiffusionTransformerBSplineSketchImagePolicy.conditional_sample
    decode_relative_coefficients = (
        DiffusionTransformerBSplineSketchImagePolicy.decode_relative_coefficients
    )
    lead_steps = DiffusionTransformerBSplineSketchImagePolicy.lead_steps
    sketch_lead = DiffusionTransformerBSplineSketchImagePolicy.sketch_lead

    def __init__(
        self,
        noise_scheduler: DDPMScheduler,
        horizon: int,
        obs_dim: int,
        action_dim: int,
        n_action_steps: int,
        n_obs_steps: int,
        sketch_dim: int,
        num_control_points: int,
        spline_degree: int = 3,
        num_path_samples: int = 64,
        action_loss_weight: float = 1.0,
        sketch_loss_weight: float = 0.2,
        independent_timesteps: bool = True,
        sketch_lead: float = 0.0,
        num_inference_steps=None,
        n_layer=8,
        n_cond_layers=0,
        n_head=4,
        n_emb=256,
        p_drop_emb=0.0,
        p_drop_attn=0.01,
        causal_attn=True,
        time_as_cond=True,
        obs_as_cond=True,
        conditioning="adaln_zero",
        **kwargs,
    ):
        if not obs_as_cond:
            raise ValueError("The low-dimensional sketch policy requires conditioning")
        if sketch_dim > obs_dim:
            raise ValueError("sketch_dim cannot exceed obs_dim")
        if num_control_points <= spline_degree:
            raise ValueError("num_control_points must be greater than spline_degree")
        if (independent_timesteps or sketch_lead) and conditioning != "adaln_zero":
            raise ValueError(
                "independent timesteps / sketch lead require adaln_zero conditioning"
            )
        if sketch_lead and not independent_timesteps:
            raise ValueError("sketch_lead requires independent_timesteps training")
        if not 0.0 <= sketch_lead <= 1.0:
            raise ValueError("sketch_lead must be in [0, 1]")
        if not causal_attn or not time_as_cond:
            raise ValueError("The sketch policy requires causal target attention")

        super().__init__()
        self.model = BSplineSketchTransformerForDiffusion(
            sketch_dim=sketch_dim,
            action_dim=action_dim,
            num_sketch_tokens=num_control_points - 1,
            action_horizon=horizon,
            n_obs_steps=n_obs_steps,
            cond_dim=obs_dim,
            n_layer=n_layer,
            n_head=n_head,
            n_emb=n_emb,
            p_drop_emb=p_drop_emb,
            p_drop_attn=p_drop_attn,
            causal_attn=causal_attn,
            time_as_cond=time_as_cond,
            obs_as_cond=obs_as_cond,
            n_cond_layers=n_cond_layers,
            conditioning=conditioning,
        )
        basis = bspline_basis_matrix(
            np.linspace(0.0, 1.0, num_path_samples),
            num_control_points,
            spline_degree,
        )
        self.register_buffer("spline_basis", torch.from_numpy(basis).float())
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.sketch_dim = sketch_dim
        self.num_control_points = num_control_points
        self.num_sketch_tokens = num_control_points - 1
        self.spline_degree = spline_degree
        self.independent_timesteps = independent_timesteps
        self.sketch_lead = sketch_lead
        self.action_obs_keys = None
        self.sketch_clean_prob = 0.0
        self.num_path_samples = num_path_samples
        self.action_loss_weight = action_loss_weight
        self.sketch_loss_weight = sketch_loss_weight
        self.loss_components = {}
        self.kwargs = kwargs
        self.num_inference_steps = (
            noise_scheduler.config.num_train_timesteps
            if num_inference_steps is None
            else num_inference_steps
        )

    def _encode_observations(self, normalized_obs: torch.Tensor) -> torch.Tensor:
        return normalized_obs[:, : self.n_obs_steps]

    def _current_sketch_position(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, self.n_obs_steps - 1, -self.sketch_dim :]

    def _action_condition(self, normalized_obs: torch.Tensor):
        return None

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def get_optimizer(
        self,
        transformer_weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float],
        obs_encoder_weight_decay: float = 0.0,
    ) -> torch.optim.Optimizer:
        del obs_encoder_weight_decay
        return torch.optim.AdamW(
            self.model.get_optim_groups(weight_decay=transformer_weight_decay),
            lr=learning_rate,
            betas=tuple(betas),
        )

    @staticmethod
    def _obs_tensor(obs) -> torch.Tensor:
        return obs["obs"] if isinstance(obs, dict) else obs

    def predict_action(
        self, obs_dict, noise_sign=1.0, generator=None
    ) -> Dict[str, torch.Tensor]:
        obs = self._obs_tensor(obs_dict)
        normalized_obs = self.normalizer["obs"].normalize(obs)
        batch_size = normalized_obs.shape[0]
        normalized_coefficients, normalized_action = self.conditional_sample(
            (batch_size, self.num_sketch_tokens, self.sketch_dim),
            (batch_size, self.horizon, self.action_dim),
            cond=self._encode_observations(normalized_obs),
            generator=generator,
            noise_sign=noise_sign,
            **self.kwargs,
        )
        coefficients = self.normalizer["plan"].unnormalize(normalized_coefficients)
        relative_path = self.decode_relative_coefficients(coefficients)
        action_pred = self.normalizer["action"].unnormalize(normalized_action)
        start = self.n_obs_steps - 1
        return {
            "action": action_pred[:, start : start + self.n_action_steps],
            "action_pred": action_pred,
            "sketch_coeff_normalized": normalized_coefficients,
            "sketch_coeff_relative": coefficients,
            "sketch_path_relative": relative_path,
            "sketch_path": self._current_sketch_position(obs).unsqueeze(1)
            + relative_path,
        }

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "valid_mask" in batch:
            raise ValueError("valid masks are not supported")
        normalized_obs = self.normalizer["obs"].normalize(batch["obs"])
        normalized_action = self.normalizer["action"].normalize(batch["action"])
        normalized_sketch = self.normalizer["plan"].normalize(batch["sketch_coeff"])
        sketch_noise = torch.randn_like(normalized_sketch)
        action_noise = torch.randn_like(normalized_action)
        batch_size = normalized_action.shape[0]
        num_timesteps = self.noise_scheduler.config.num_train_timesteps
        action_timesteps = torch.randint(
            0, num_timesteps, (batch_size,), device=normalized_action.device
        ).long()
        sketch_timesteps = (
            torch.randint(
                0, num_timesteps, (batch_size,), device=normalized_action.device
            ).long()
            if self.independent_timesteps
            else action_timesteps
        )
        model_timestep = (
            (sketch_timesteps, action_timesteps)
            if self.independent_timesteps
            else action_timesteps
        )
        noisy_sketch = self.noise_scheduler.add_noise(
            normalized_sketch, sketch_noise, sketch_timesteps
        )
        noisy_action = self.noise_scheduler.add_noise(
            normalized_action, action_noise, action_timesteps
        )
        sketch_prediction, action_prediction = self.model(
            noisy_sketch,
            noisy_action,
            model_timestep,
            self._encode_observations(normalized_obs),
        )
        if self.noise_scheduler.config.prediction_type != "epsilon":
            raise ValueError("The sketch policy requires epsilon prediction")
        sketch_loss = F.mse_loss(sketch_prediction, sketch_noise)
        action_loss = F.mse_loss(action_prediction, action_noise)
        total_loss = (
            self.action_loss_weight * action_loss
            + self.sketch_loss_weight * sketch_loss
        )
        self.loss_components = {
            "action_loss": action_loss.detach(),
            "sketch_loss": sketch_loss.detach(),
            "total_loss": total_loss.detach(),
        }
        return total_loss
