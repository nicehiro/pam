import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.bspline_sketch_targets import bspline_basis_matrix
from diffusion_policy.model.diffusion.bspline_sketch_transformer_for_diffusion import (
    BSplineSketchTransformerForDiffusion,
)
from diffusion_policy.policy.diffusion_transformer_hybrid_image_policy import (
    DiffusionTransformerHybridImagePolicy,
)


class DiffusionTransformerBSplineSketchImagePolicy(
    DiffusionTransformerHybridImagePolicy
):
    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: DDIMScheduler,
        horizon: int,
        n_action_steps: int,
        n_obs_steps: int,
        sketch_obs_keys: Sequence[str],
        sketch_dim: int,
        num_control_points: int,
        spline_degree: int = 3,
        num_path_samples: int = 64,
        action_loss_weight: float = 1.0,
        sketch_loss_weight: float = 0.2,
        independent_timesteps: bool = False,
        sketch_lead: float = 0.0,
        action_obs_keys: Optional[Sequence[str]] = None,
        sketch_clean_prob: float = 0.0,
        num_inference_steps=None,
        crop_shape=(76, 76),
        obs_encoder_group_norm=False,
        eval_fixed_crop=False,
        n_layer=8,
        n_cond_layers=0,
        n_head=4,
        n_emb=256,
        p_drop_emb=0.0,
        p_drop_attn=0.3,
        causal_attn=True,
        time_as_cond=True,
        obs_as_cond=True,
        conditioning="token",
        pred_action_steps_only=False,
        **kwargs,
    ):
        if not obs_as_cond or pred_action_steps_only:
            raise ValueError("The sketch policy requires observation conditioning")
        if (independent_timesteps or sketch_lead) and conditioning != "adaln_zero":
            raise ValueError(
                "independent timesteps / sketch lead require adaln_zero conditioning"
            )
        if sketch_lead and not independent_timesteps:
            raise ValueError("sketch_lead requires independent_timesteps training")
        if not 0.0 <= sketch_lead <= 1.0:
            raise ValueError("sketch_lead is a fraction of the inference budget in [0, 1]")
        if not causal_attn or not time_as_cond:
            raise ValueError("The sketch policy requires causal target attention")
        if num_control_points <= spline_degree:
            raise ValueError("num_control_points must be greater than spline_degree")
        sketch_obs_keys = tuple(sketch_obs_keys)
        if sum(shape_meta["obs"][key]["shape"][0] for key in sketch_obs_keys) != sketch_dim:
            raise ValueError("sketch_obs_keys do not match sketch_dim")
        action_cond_dim = None
        if action_obs_keys is not None:
            action_obs_keys = tuple(action_obs_keys)
            if not independent_timesteps:
                raise ValueError("action_obs_keys requires independent_timesteps training")
            for key in action_obs_keys:
                if shape_meta["obs"][key].get("type", "low_dim") != "low_dim":
                    raise ValueError("action_obs_keys must be low-dimensional observations")
            action_cond_dim = sum(shape_meta["obs"][key]["shape"][0] for key in action_obs_keys)
        if not 0.0 <= sketch_clean_prob <= 1.0:
            raise ValueError("sketch_clean_prob must be in [0, 1]")

        super().__init__(
            shape_meta=shape_meta,
            noise_scheduler=noise_scheduler,
            horizon=horizon,
            n_action_steps=n_action_steps,
            n_obs_steps=n_obs_steps,
            num_inference_steps=num_inference_steps,
            crop_shape=crop_shape,
            obs_encoder_group_norm=obs_encoder_group_norm,
            eval_fixed_crop=eval_fixed_crop,
            n_layer=n_layer,
            n_cond_layers=n_cond_layers,
            n_head=n_head,
            n_emb=n_emb,
            p_drop_emb=p_drop_emb,
            p_drop_attn=p_drop_attn,
            causal_attn=causal_attn,
            time_as_cond=time_as_cond,
            obs_as_cond=obs_as_cond,
            conditioning=conditioning,
            pred_action_steps_only=pred_action_steps_only,
            **kwargs,
        )
        self.model = BSplineSketchTransformerForDiffusion(
            sketch_dim=sketch_dim,
            action_dim=self.action_dim,
            num_sketch_tokens=num_control_points - 1,
            action_horizon=horizon,
            n_obs_steps=n_obs_steps,
            cond_dim=self.obs_feature_dim,
            action_cond_dim=action_cond_dim,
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
        self.sketch_obs_keys = sketch_obs_keys
        self.sketch_dim = sketch_dim
        self.num_control_points = num_control_points
        self.num_sketch_tokens = num_control_points - 1
        self.spline_degree = spline_degree
        self.independent_timesteps = independent_timesteps
        self.sketch_lead = sketch_lead
        self.action_obs_keys = action_obs_keys
        self.sketch_clean_prob = sketch_clean_prob
        self.num_path_samples = num_path_samples
        self.action_loss_weight = action_loss_weight
        self.sketch_loss_weight = sketch_loss_weight
        self.loss_components = {}

    def _encode_observations(
        self, normalized_obs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        batch_size = next(iter(normalized_obs.values())).shape[0]
        obs = dict_apply(
            normalized_obs,
            lambda value: value[:, : self.n_obs_steps].reshape(
                -1, *value.shape[2:]
            ),
        )
        features = self.obs_encoder(obs)
        return features.reshape(batch_size, self.n_obs_steps, -1)

    @property
    def sketch_lead(self) -> float:
        return self._sketch_lead

    @sketch_lead.setter
    def sketch_lead(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"sketch_lead is a fraction of the inference budget in [0, 1], got {value}"
            )
        self._sketch_lead = float(value)

    def lead_steps(self, num_steps: int) -> int:
        """Sketch lead as an integer step offset for a ``num_steps`` sampler.

        ``sketch_lead`` is a fraction of the inference budget so that one lead
        value denotes the same relative head start at every step count; the
        resulting extra forward passes scale with the budget instead of being
        fixed. Rounding is half-up so 1/16 of 8 steps is 1 step, not 0.
        """
        return int(math.floor(self.sketch_lead * num_steps + 0.5))

    def _current_sketch_position(
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return torch.cat(
            [
                obs_dict[key][:, self.n_obs_steps - 1]
                for key in self.sketch_obs_keys
            ],
            dim=-1,
        )

    def _action_condition(
        self, normalized_obs: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if self.action_obs_keys is None:
            return None
        return torch.cat(
            [normalized_obs[key][:, : self.n_obs_steps] for key in self.action_obs_keys],
            dim=-1,
        )

    def conditional_sample(
        self,
        sketch_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
        cond: torch.Tensor,
        generator=None,
        noise_sign=1.0,
        action_cond: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        def sample_noise(shape):
            if isinstance(generator, (tuple, list)):
                if len(generator) != shape[0]:
                    raise ValueError("one generator is required per batch element")
                return torch.stack([
                    torch.randn(shape[1:], dtype=self.dtype, device=self.device,
                                generator=item)
                    for item in generator
                ]) * noise_sign
            return torch.randn(shape, dtype=self.dtype, device=self.device,
                               generator=generator) * noise_sign

        sketch = sample_noise(sketch_shape)
        action = sample_noise(action_shape)
        if isinstance(generator, (tuple, list)):
            if not isinstance(self.noise_scheduler, DDIMScheduler) or kwargs.get("eta", 0.0) != 0:
                raise ValueError("per-example generators require deterministic DDIM")
            generator = None
        self.noise_scheduler.set_timesteps(self.num_inference_steps)
        timesteps = self.noise_scheduler.timesteps
        extra = {} if action_cond is None else {"action_cond": action_cond}
        lead = self.lead_steps(len(timesteps))
        if lead == 0:
            for timestep in timesteps:
                model_timestep = (
                    (timestep, timestep) if self.independent_timesteps else timestep
                )
                sketch_prediction, action_prediction = self.model(
                    sketch, action, model_timestep, cond, **extra
                )
                sketch = self.noise_scheduler.step(
                    sketch_prediction,
                    timestep,
                    sketch,
                    generator=generator,
                    **kwargs,
                ).prev_sample
                action = self.noise_scheduler.step(
                    action_prediction,
                    timestep,
                    action,
                    generator=generator,
                    **kwargs,
                ).prev_sample
            return sketch, action

        # sketch-leads schedule: warm up the sketch by `lead` steps (sketch
        # tokens never attend to action tokens), then denoise jointly with
        # the sketch `lead` steps ahead of the actions.
        num_steps = len(timesteps)
        for index in range(min(lead, num_steps)):
            sketch_timestep = timesteps[index]
            sketch_prediction, _ = self.model(
                sketch, action, (sketch_timestep, timesteps[0]), cond, **extra
            )
            sketch = self.noise_scheduler.step(
                sketch_prediction,
                sketch_timestep,
                sketch,
                generator=generator,
                **kwargs,
            ).prev_sample
        for index in range(num_steps):
            action_timestep = timesteps[index]
            sketch_index = index + lead
            sketch_timestep = timesteps[min(sketch_index, num_steps - 1)]
            sketch_prediction, action_prediction = self.model(
                sketch, action, (sketch_timestep, action_timestep), cond, **extra
            )
            if sketch_index < num_steps:
                sketch = self.noise_scheduler.step(
                    sketch_prediction,
                    sketch_timestep,
                    sketch,
                    generator=generator,
                    **kwargs,
                ).prev_sample
            action = self.noise_scheduler.step(
                action_prediction,
                action_timestep,
                action,
                generator=generator,
                **kwargs,
            ).prev_sample
        return sketch, action

    def decode_relative_coefficients(
        self, coefficients: torch.Tensor
    ) -> torch.Tensor:
        expected = (self.num_sketch_tokens, self.sketch_dim)
        if coefficients.shape[-2:] != expected:
            raise ValueError(f"unexpected sketch coefficient shape {coefficients.shape}")
        start = torch.zeros_like(coefficients[:, :1])
        complete = torch.cat([start, coefficients], dim=1)
        return torch.einsum("sm,bmd->bsd", self.spline_basis, complete)

    def predict_action(
        self, obs_dict: Dict[str, torch.Tensor], noise_sign=1.0, generator=None
    ) -> Dict[str, torch.Tensor]:
        if "past_action" in obs_dict:
            raise ValueError("past actions are not supported")
        normalized_obs = self.normalizer.normalize(obs_dict)
        batch_size = next(iter(normalized_obs.values())).shape[0]
        condition = self._encode_observations(normalized_obs)
        normalized_coefficients, normalized_action = self.conditional_sample(
            (batch_size, self.num_sketch_tokens, self.sketch_dim),
            (batch_size, self.horizon, self.action_dim),
            cond=condition,
            generator=generator,
            noise_sign=noise_sign,
            action_cond=self._action_condition(normalized_obs),
            **self.kwargs,
        )

        coefficients = self.normalizer["plan"].unnormalize(
            normalized_coefficients
        )
        relative_path = self.decode_relative_coefficients(coefficients)
        current_position = self._current_sketch_position(obs_dict)
        action_pred = self.normalizer["action"].unnormalize(normalized_action)
        start = self.n_obs_steps - 1
        action = action_pred[:, start : start + self.n_action_steps]
        return {
            "action": action,
            "action_pred": action_pred,
            "sketch_coeff_normalized": normalized_coefficients,
            "sketch_coeff_relative": coefficients,
            "sketch_path_relative": relative_path,
            "sketch_path": current_position.unsqueeze(1) + relative_path,
        }

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "valid_mask" in batch:
            raise ValueError("valid masks are not supported")
        normalized_obs = self.normalizer.normalize(batch["obs"])
        normalized_action = self.normalizer["action"].normalize(batch["action"])
        normalized_sketch = self.normalizer["plan"].normalize(
            batch["sketch_coeff"]
        )
        condition = self._encode_observations(normalized_obs)

        sketch_noise = torch.randn_like(normalized_sketch)
        action_noise = torch.randn_like(normalized_action)
        batch_size = normalized_action.shape[0]
        num_train_timesteps = self.noise_scheduler.config.num_train_timesteps
        timesteps = torch.randint(
            0,
            num_train_timesteps,
            (batch_size,),
            device=normalized_action.device,
        ).long()
        if self.independent_timesteps:
            sketch_timesteps = torch.randint(
                0,
                num_train_timesteps,
                (batch_size,),
                device=normalized_action.device,
            ).long()
            if self.sketch_clean_prob > 0.0:
                clean = torch.rand(batch_size, device=sketch_timesteps.device) < self.sketch_clean_prob
                sketch_timesteps = torch.where(clean, torch.zeros_like(sketch_timesteps), sketch_timesteps)
            model_timestep = (sketch_timesteps, timesteps)
        else:
            sketch_timesteps = timesteps
            model_timestep = timesteps
        noisy_sketch = self.noise_scheduler.add_noise(
            normalized_sketch, sketch_noise, sketch_timesteps
        )
        noisy_action = self.noise_scheduler.add_noise(
            normalized_action, action_noise, timesteps
        )
        action_cond = self._action_condition(normalized_obs)
        sketch_prediction, action_prediction = self.model(
            noisy_sketch, noisy_action, model_timestep, condition,
            **({} if action_cond is None else {"action_cond": action_cond}),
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
