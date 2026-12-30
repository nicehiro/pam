from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from diffusion_policy.model.diffusion.transformer_for_diffusion import (
    TransformerForDiffusion,
)


def build_joint_attention_masks(
    num_sketch_tokens: int,
    action_horizon: int,
    n_obs_steps: int,
    include_time_column: bool = True,
    separate_action_memory: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """With ``separate_action_memory`` the memory holds a second block of
    ``n_obs_steps`` tokens that only the action rows may read; the action rows
    then never see the full observation features and must reach the scene
    through the sketch tokens."""
    total = num_sketch_tokens + action_horizon
    target_allowed = torch.zeros((total, total), dtype=torch.bool)
    target_allowed[:num_sketch_tokens, :num_sketch_tokens] = torch.tril(
        torch.ones((num_sketch_tokens, num_sketch_tokens), dtype=torch.bool)
    )
    for action_idx in range(action_horizon):
        row = num_sketch_tokens + action_idx
        target_allowed[row, num_sketch_tokens : row + 1] = True
        if action_idx >= n_obs_steps - 1:
            target_allowed[row, :num_sketch_tokens] = True

    offset = 1 if include_time_column else 0
    action_offset = offset + n_obs_steps if separate_action_memory else offset
    memory_allowed = torch.zeros(
        (total, action_offset + n_obs_steps), dtype=torch.bool
    )
    if include_time_column:
        memory_allowed[:, 0] = True
    memory_allowed[:num_sketch_tokens, offset : offset + n_obs_steps] = True
    for action_idx in range(action_horizon):
        visible_obs = min(action_idx + 1, n_obs_steps)
        memory_allowed[
            num_sketch_tokens + action_idx,
            action_offset : action_offset + visible_obs,
        ] = True

    target_mask = torch.zeros_like(target_allowed, dtype=torch.float32)
    target_mask.masked_fill_(~target_allowed, float("-inf"))
    memory_mask = torch.zeros_like(memory_allowed, dtype=torch.float32)
    memory_mask.masked_fill_(~memory_allowed, float("-inf"))
    return target_mask, memory_mask


class BSplineSketchTransformerForDiffusion(TransformerForDiffusion):
    def __init__(
        self,
        sketch_dim: int,
        action_dim: int,
        num_sketch_tokens: int,
        action_horizon: int,
        n_obs_steps: int,
        cond_dim: int,
        action_cond_dim: Optional[int] = None,
        **kwargs,
    ) -> None:
        joint_horizon = num_sketch_tokens + action_horizon
        super().__init__(
            input_dim=action_dim,
            output_dim=action_dim,
            horizon=joint_horizon,
            n_obs_steps=n_obs_steps,
            cond_dim=cond_dim,
            **kwargs,
        )
        if self.encoder_only or not self.time_as_cond or not self.obs_as_cond:
            raise ValueError(
                "The sketch Transformer requires time and observations as conditions"
            )

        n_emb = self.input_emb.out_features
        del self.input_emb
        del self.head
        del self.pos_emb
        self.sketch_input_emb = nn.Linear(sketch_dim, n_emb)
        self.action_input_emb = nn.Linear(action_dim, n_emb)
        self.sketch_head = nn.Linear(n_emb, sketch_dim)
        self.action_head = nn.Linear(n_emb, action_dim)
        self.sketch_pos_emb = nn.Parameter(
            torch.empty(1, num_sketch_tokens, n_emb)
        )
        self.action_pos_emb = nn.Parameter(torch.empty(1, action_horizon, n_emb))
        self.sketch_type_emb = nn.Parameter(torch.empty(1, 1, n_emb))
        for module in (
            self.sketch_input_emb,
            self.action_input_emb,
            self.sketch_head,
            self.action_head,
        ):
            self._init_weights(module)
        for parameter in (
            self.sketch_pos_emb,
            self.action_pos_emb,
            self.sketch_type_emb,
        ):
            nn.init.normal_(parameter, mean=0.0, std=0.02)

        self.action_cond_emb = None
        if action_cond_dim is not None:
            self.action_cond_emb = nn.Linear(action_cond_dim, n_emb)
            self.action_cond_pos_emb = nn.Parameter(
                torch.zeros(1, n_obs_steps, n_emb)
            )
            self._init_weights(self.action_cond_emb)
        target_mask, memory_mask = build_joint_attention_masks(
            num_sketch_tokens,
            action_horizon,
            n_obs_steps,
            include_time_column=self.conditioning == "token",
            separate_action_memory=action_cond_dim is not None,
        )
        self.mask = target_mask.to(self.mask.device)
        self.memory_mask = memory_mask.to(self.memory_mask.device)
        self.sketch_dim = sketch_dim
        self.action_dim = action_dim
        self.num_sketch_tokens = num_sketch_tokens
        self.action_horizon = action_horizon
        if self.conditioning == "adaln_zero":
            for head in (self.sketch_head, self.action_head):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def get_optim_groups(self, weight_decay: float = 1e-3):
        decay = set()
        no_decay = set()
        whitelist = (nn.Linear, nn.MultiheadAttention)
        blacklist = (nn.LayerNorm, nn.Embedding)
        for module_name, module in self.named_modules():
            for parameter_name, _ in module.named_parameters():
                full_name = (
                    f"{module_name}.{parameter_name}"
                    if module_name
                    else parameter_name
                )
                if parameter_name.endswith("bias") or parameter_name.startswith("bias"):
                    no_decay.add(full_name)
                elif parameter_name.endswith("weight") and isinstance(module, whitelist):
                    decay.add(full_name)
                elif parameter_name.endswith("weight") and isinstance(module, blacklist):
                    no_decay.add(full_name)

        no_decay.update(
            {
                "sketch_pos_emb",
                "action_pos_emb",
                "sketch_type_emb",
                "cond_pos_emb",
                "action_cond_pos_emb",
                "_dummy_variable",
            }
        )
        parameters = dict(self.named_parameters())
        no_decay.intersection_update(parameters)
        if decay & no_decay:
            raise RuntimeError("optimizer parameter groups overlap")
        missing = parameters.keys() - (decay | no_decay)
        if missing:
            raise RuntimeError(f"optimizer parameters not classified: {sorted(missing)}")
        return [
            {
                "params": [parameters[name] for name in sorted(decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [parameters[name] for name in sorted(no_decay)],
                "weight_decay": 0.0,
            },
        ]

    def forward(
        self,
        sketch: torch.Tensor,
        action: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        cond: Optional[torch.Tensor] = None,
        action_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if sketch.shape[1:] != (self.num_sketch_tokens, self.sketch_dim):
            raise ValueError("unexpected sketch shape")
        if (action_cond is None) != (self.action_cond_emb is None):
            raise ValueError("action_cond must be given iff action_cond_dim is set")
        if action.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError("unexpected action shape")
        if sketch.shape[0] != action.shape[0]:
            raise ValueError("sketch and action batch sizes must match")

        def as_batch(value: Union[torch.Tensor, float, int]) -> torch.Tensor:
            if not torch.is_tensor(value):
                value = torch.tensor(
                    [value], dtype=torch.long, device=sketch.device
                )
            elif value.ndim == 0:
                value = value[None].to(sketch.device)
            return value.expand(sketch.shape[0])

        if isinstance(timestep, (tuple, list)):
            if self.conditioning != "adaln_zero":
                raise ValueError(
                    "per-group timesteps require adaln_zero conditioning"
                )
            sketch_timesteps, action_timesteps = (
                as_batch(timestep[0]),
                as_batch(timestep[1]),
            )
            timesteps = action_timesteps
        else:
            timesteps = as_batch(timestep)
            sketch_timesteps = action_timesteps = timesteps
        time_embedding = self.time_emb(timesteps).unsqueeze(1)

        t_emb = None
        if self.conditioning == "adaln_zero":
            sketch_t_emb = self.time_mlp(self.time_emb(sketch_timesteps))
            action_t_emb = self.time_mlp(self.time_emb(action_timesteps))
            t_emb = torch.cat(
                [
                    sketch_t_emb.unsqueeze(1).expand(
                        -1, self.num_sketch_tokens, -1
                    ),
                    action_t_emb.unsqueeze(1).expand(
                        -1, self.action_horizon, -1
                    ),
                ],
                dim=1,
            )
            condition_embeddings = self.cond_obs_emb(cond)
        else:
            condition_embeddings = torch.cat(
                [time_embedding, self.cond_obs_emb(cond)], dim=1
            )
        condition_embeddings = condition_embeddings + self.cond_pos_emb[
            :, : condition_embeddings.shape[1]
        ]
        memory = self.encoder(self.drop(condition_embeddings))
        if action_cond is not None:
            action_memory = self.encoder(self.drop(
                self.action_cond_emb(action_cond) + self.action_cond_pos_emb
            ))
            memory = torch.cat([memory, action_memory], dim=1)

        sketch_embedding = self.sketch_input_emb(sketch)
        sketch_embedding = (
            sketch_embedding + self.sketch_pos_emb + self.sketch_type_emb
        )
        action_embedding = self.action_input_emb(action) + self.action_pos_emb
        target = torch.cat([sketch_embedding, action_embedding], dim=1)
        if self.conditioning == "adaln_zero":
            decoded = self.decoder(
                tgt=self.drop(target),
                memory=memory,
                t_emb=t_emb,
                tgt_mask=self.mask,
                memory_mask=self.memory_mask,
            )
        else:
            decoded = self.decoder(
                tgt=self.drop(target),
                memory=memory,
                tgt_mask=self.mask,
                memory_mask=self.memory_mask,
            )
        decoded = self._final_norm(decoded, t_emb)
        sketch_decoded = decoded[:, : self.num_sketch_tokens]
        action_decoded = decoded[:, self.num_sketch_tokens :]
        return self.sketch_head(sketch_decoded), self.action_head(action_decoded)
