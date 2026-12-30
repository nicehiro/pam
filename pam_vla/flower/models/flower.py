import functools
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
import einops
from timm.layers.mlp import Mlp
from transformers import AutoModelForCausalLM, AutoProcessor

from flower.models.networks.transformers import (
    TimestepEmbedder,
    SharedAdaLNController,
    RmsNorm,
    FreqEmbedder,
    ActionSpaceEmbedderParameter,
    FlowBlock,
    stateless_norm,
)
from flower.models.networks.pre_vlm_selector import (
    ProprioTextTokenizer,
    PreVLMVisionSelector,
)
from flower.utils.lr_schedulers.tri_stage_scheduler import TriStageLRScheduler
from flower.utils.profiler import FlowerProfiler
from flower.models.utils import ActionIndex, generate_policy_prompt

logger = logging.getLogger(__name__)

SKETCH_REPRESENTATIONS = {
    "bspline",
    "arc_phase_points",
    "uniform_time_points",
}


class FLOWERVLA(pl.LightningModule):
    def __init__(
        self,
        # VLM Configuration
        vlm_path: str = "microsoft/Florence-2-base",
        freeze_florence: bool = False,
        freeze_vision_tower: bool = False,
        freeze_vlm_embeddings: bool = False,
        vlm_prompt_style: str = "default",
        token_dropout: float = 0.2,

        # Model Structure
        multistep: int = 10,
        num_sampling_steps: int = 5,
        lowdim_obs_dim: int = 7,
        action_dim: int = 7,
        act_window_size: int = 10,

        # Model flags
        use_second_view: bool = False,
        second_view_key: str = 'image_wrist',
        action_type_adaln: bool = True,
        use_causal_attention: bool = True,
        use_cross_attn: bool = True,
        use_adaln_cond: bool = False,
        use_readout_token: bool = False,
        return_act_chunk: bool = False,

        # Pre-VLM Vision Token Selection (LightVLA-style)
        # Selects vision patches BEFORE VLM encoder using text-tokenized queries
        use_pre_vlm_selection: bool = False,
        pre_vlm_selection_mode: str = "proprio",  # text | proprio | text_proprio | ctx_only
        pre_vlm_use_residual: bool = True,
        pre_vlm_num_bins: int = 256,
        pre_vlm_min_value: float = -3.0,
        pre_vlm_max_value: float = 3.0,
        pre_vlm_noise_start: float = 1.0,
        pre_vlm_noise_end: float = 0.01,
        pre_vlm_select_text_tokens: bool = False,
        pre_vlm_text_keep_mass: float = 0.9,
        pre_vlm_text_keep_first: int = 8,
        pre_vlm_text_min_tokens: int = 8,
        pre_vlm_text_max_tokens: int = 32,

        # DiT Configuration
        sampling_type: str = 'ln',
        dit_dim: int = 512,
        n_heads: int = 16,
        n_layers: int = 12,
        attn_pdrop: float = 0.1,
        resid_pdrop: float = 0.1,
        mlp_pdrop: float = 0.1,

        # RoPE Configuration
        use_rope: bool = False,
        use_nope: bool = False,
        query_seq_len: int = 128,
        rope_theta: float = 32.0,

        # Optimizer Configuration
        optimizer_type: str = "adamw",
        optimizer: DictConfig = None,
        lr_scheduler: DictConfig = None,
        dit_lr_scale: float = 1.0,
        vlm_weight_decay: Optional[float] = None,

        # Proprioception Input Conditioning
        use_proprio_input: bool = False,
        proprio_input_dim: int = 9,
        proprio_noise_std: float = 0.0,
        proprio_history_len: int = 1,
        proprio_history_stride: int = 1,
        proprio_history_mode: str = "tokens",
        proprio_history_dropout: float = 0.0,

        # Sketch Configuration (SketchVLA)
        use_sketches: bool = False,
        sketch_dim: int = 7,
        num_sketch_tokens: int = 11,
        sketch_representation: str = "bspline",
        sketch_spline_samples: int = 64,
        sketch_loss_weight: float = 1.0,
        sketch_path_loss_weight: float = 0.0,
        mask_zero_sketch_loss: bool = False,
        action_loss_weight: float = 1.0,
        sketch_attn_mode: str = "full",
        sketch_flow_mode: str = "shared",
        sketch_train_timestep_mode: str = "front",
        sketch_shared_timestep_prob: float = 1.0,
        sketch_lead_fraction: float = 0.5,
        sketch_front_group_lead: float = 0.5,
        sketch_front_sketch_lead: float = 0.15,
        sketch_front_action_lead: float = 0.15,
        sketch_bidirectional_attn: bool = False,

        load_pretrained: bool = False,
        pretrained_model_path: str = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.action_space_index = ActionIndex()

        if num_sketch_tokens < 1:
            raise ValueError("num_sketch_tokens must be positive")
        if sketch_representation not in SKETCH_REPRESENTATIONS:
            raise ValueError(f"Unknown sketch representation: {sketch_representation}")
        if sketch_spline_samples < 2:
            raise ValueError("sketch_spline_samples must be at least 2")

        # Initialize model flags and configurations
        self._init_flags(
            use_second_view=use_second_view,
            use_causal_attention=use_causal_attention,
            use_cross_attn=use_cross_attn,
            use_adaln_cond=use_adaln_cond,
            use_readout_token=use_readout_token,
            use_rope=use_rope,
            use_nope=use_nope,
            vlm_prompt_style=vlm_prompt_style,
            token_dropout=token_dropout,
            action_type_adaln=action_type_adaln,
            sampling_type=sampling_type,
            return_act_chunk=return_act_chunk,
            second_view_key=second_view_key,
            # Pre-VLM selection config
            use_pre_vlm_selection=use_pre_vlm_selection,
            pre_vlm_selection_mode=pre_vlm_selection_mode,
            pre_vlm_use_residual=pre_vlm_use_residual,
            pre_vlm_num_bins=pre_vlm_num_bins,
            pre_vlm_min_value=pre_vlm_min_value,
            pre_vlm_max_value=pre_vlm_max_value,
            pre_vlm_noise_start=pre_vlm_noise_start,
            pre_vlm_noise_end=pre_vlm_noise_end,
            # Optimizer / Proprio input config
            freeze_vlm_embeddings=freeze_vlm_embeddings,
            dit_lr_scale=dit_lr_scale,
            vlm_weight_decay=vlm_weight_decay,
            use_proprio_input=use_proprio_input,
            proprio_input_dim=proprio_input_dim,
            proprio_noise_std=proprio_noise_std,
            proprio_history_len=proprio_history_len,
            proprio_history_stride=proprio_history_stride,
            proprio_history_mode=proprio_history_mode,
            proprio_history_dropout=proprio_history_dropout,
            # Sketch config
            use_sketches=use_sketches,
            sketch_dim=sketch_dim,
            num_sketch_tokens=num_sketch_tokens,
            sketch_representation=sketch_representation,
            sketch_spline_samples=sketch_spline_samples,
            sketch_loss_weight=sketch_loss_weight,
            sketch_path_loss_weight=sketch_path_loss_weight,
            mask_zero_sketch_loss=mask_zero_sketch_loss,
            action_loss_weight=action_loss_weight,
            sketch_attn_mode=sketch_attn_mode,
            sketch_flow_mode=sketch_flow_mode,
            sketch_train_timestep_mode=sketch_train_timestep_mode,
            sketch_shared_timestep_prob=sketch_shared_timestep_prob,
            sketch_lead_fraction=sketch_lead_fraction,
            sketch_front_group_lead=sketch_front_group_lead,
            sketch_front_sketch_lead=sketch_front_sketch_lead,
            sketch_front_action_lead=sketch_front_action_lead,
            sketch_bidirectional_attn=sketch_bidirectional_attn,
        )
        self.obs_modalities = []
        # Initialize model dimensions
        self._init_dimensions(
            dit_dim=dit_dim,
            n_heads=n_heads,
            lowdim_obs_dim=lowdim_obs_dim,
            action_dim=action_dim,
            act_window_size=act_window_size,
            multistep=multistep,
            num_sampling_steps=num_sampling_steps,
        )
        self.target_modality = "actions"
        # Setup VLM and core components
        self._setup_vlm(vlm_path, freeze_vision_tower, freeze_florence)
        hidden_dim = self.vlm.config.text_config.d_model
        self.vlm_latent_dim = hidden_dim
        self.action_type_adaln = action_type_adaln
        # Setup DiT components
        self._setup_dit_components(
            dit_dim=dit_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            lowdim_obs_dim=lowdim_obs_dim,
            action_dim=action_dim,
            act_window_size=act_window_size,
            hidden_dim=hidden_dim,
            attn_pdrop=attn_pdrop,
            resid_pdrop=resid_pdrop,
            mlp_pdrop=mlp_pdrop,
            use_cross_attn=use_cross_attn,
            use_rope=use_rope,
            use_nope=use_nope,
            query_seq_len=query_seq_len,
            rope_theta=rope_theta,
        )

        # Initialize state tracking
        self.rollout_step_counter = 0
        self.pred_action_seq = None
        self.modality_scope = "lang"
        self._default_action_name = self.action_space_index.get_action_name(1)
        self._eval_text_cache: Dict[Tuple[str, str, bool], Tuple[torch.Tensor, torch.Tensor]] = {}

        # Profiler (optional, set via set_profiler())
        self.profiler: Optional[FlowerProfiler] = None

        # Save optimizer config
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler
        self.optimizer_type = optimizer_type

        if load_pretrained and pretrained_model_path is not None:
            self._load_pretrained_weights(pretrained_model_path)

    def _load_pretrained_weights(self, pretrained_model_path: str, mean_resizing: bool = False):
        """Loads pretrained weights, handling key mismatches (e.g., different prefixes)."""
        print(f"Loading pretrained weights from {pretrained_model_path}...")
        # Determine file type and load accordingly
        if pretrained_model_path.endswith('.safetensors'):
            # Load safetensors file
            from safetensors.torch import load_file
            state_dict = load_file(pretrained_model_path, device=str(self.device))
            checkpoint = {"state_dict": state_dict}  # Create checkpoint-like structure for compatibility
            print("Loaded safetensors file")
        else:
            # Load PyTorch checkpoint (.pt, .pth, .ckpt)
            checkpoint = torch.load(
                pretrained_model_path, map_location=self.device, weights_only=False
            )
            # Extract the state dict (handle PyTorch Lightning or plain models)
            state_dict = checkpoint.get("state_dict", checkpoint)

        # Extract the state dict (handle PyTorch Lightning or plain models)
        state_dict = checkpoint.get("state_dict", checkpoint)

        if ("callbacks" in checkpoint and
                "EMA" in checkpoint["callbacks"] and
                "ema_weights" in checkpoint["callbacks"]["EMA"]):

                print("Found EMA weights in checkpoint, attempting to load them...")
                ema_weights_list = checkpoint['callbacks']['EMA']['ema_weights']

                # Get the original state dict to use as a reference for parameter names and shapes
                original_state_dict = checkpoint.get("state_dict", checkpoint)

                # Create a new state dict by matching EMA weights with original parameter names
                state_dict = {}
                ema_idx = 0

                for param_name, original_param in original_state_dict.items():
                    if ema_idx < len(ema_weights_list):
                        ema_weight = ema_weights_list[ema_idx]

                        # Check if shapes match
                        if ema_weight.shape == original_param.shape:
                            state_dict[param_name] = ema_weight
                            ema_idx += 1
                        else:
                            # Shape mismatch - try to find the correct EMA weight by shape
                            found_match = False
                            for temp_idx in range(ema_idx, min(ema_idx + 20, len(ema_weights_list))):
                                if ema_weights_list[temp_idx].shape == original_param.shape:
                                    state_dict[param_name] = ema_weights_list[temp_idx]
                                    # Swap to maintain order
                                    ema_weights_list[temp_idx], ema_weights_list[ema_idx] = ema_weights_list[ema_idx], ema_weights_list[temp_idx]
                                    ema_idx += 1
                                    found_match = True
                                    break

                            if not found_match:
                                # If no match found, use original parameter
                                print(f"Warning: No matching EMA weight found for {param_name}, using original")
                                state_dict[param_name] = original_param
                    else:
                        # No more EMA weights available, use original
                        print(f"Warning: Ran out of EMA weights at {param_name}, using original")
                        state_dict[param_name] = original_param

                print(f"Successfully matched {ema_idx} EMA weights out of {len(ema_weights_list)} total")

        # Map pretrained parameter names to the current VLM and MLP layers.
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace("agent.", "")
            if "vlm.language_encoder." in new_key:
                new_key = new_key.replace("vlm.language_encoder.", "vlm.language_model.model.encoder.")
            new_key = new_key.replace(".mlp.c_fc1.", ".mlp.fc1.")
            new_key = new_key.replace(".mlp.c_fc2.", ".mlp.fc2.")
            new_key = new_key.replace(".mlp.c_proj.", ".mlp.proj.")
            new_state_dict[new_key] = value

        # Load the state dict with strict=False to handle mismatches
        missing_keys, unexpected_keys = self.load_state_dict(new_state_dict, strict=False)

        # Log mismatches for debugging
        print(f"Pretrained weights loaded with the following issues:")
        if missing_keys:
            print(f"  ⚠️ Missing keys (not found in checkpoint, using default init): {len(missing_keys)}")
            print(f"    {missing_keys[:30]} ...")  # Show first 30 for brevity
        if unexpected_keys:
            print(f"  ⚠️ Unexpected keys (ignored): {len(unexpected_keys)}")
            print(f"    {unexpected_keys[:30]} ...")  # Show first 30 for brevity
        if not missing_keys and not unexpected_keys:
            print("  ✅ All keys matched successfully!")

        # Handle mean-resizing for missing embeddings if enabled
        if mean_resizing:
            self._initialize_new_embeddings(new_state_dict)

        return missing_keys, unexpected_keys

    def _init_flags(self, **kwargs):
        """Initialize model flags and configurations"""
        for key, value in kwargs.items():
            setattr(self, key, value)

        if self.vlm_prompt_style not in ["default", "feature_focused", "state_oriented"]:
            raise ValueError("Invalid VLM prompt style")

        if self.sampling_type not in ['ln', 'pi_zero', 'loglogistic', 'uniform', 'stratified']:
            raise ValueError(f"Invalid sampling type: {self.sampling_type}")
        if self.proprio_history_len < 1:
            raise ValueError("proprio_history_len must be >= 1")
        if self.proprio_history_stride < 1:
            raise ValueError("proprio_history_stride must be >= 1")
        if self.proprio_history_mode not in ("tokens", "summary"):
            raise ValueError(f"Invalid proprio_history_mode: {self.proprio_history_mode}")
        if not (0.0 <= self.proprio_history_dropout <= 1.0):
            raise ValueError("proprio_history_dropout must be in [0, 1]")

        if self.sketch_flow_mode not in ["shared", "independent", "sketch_lead", "front"]:
            raise ValueError(f"Invalid sketch_flow_mode: {self.sketch_flow_mode}")
        if self.sketch_train_timestep_mode not in ["front", "random_all", "group_shared", "lead_aligned"]:
            raise ValueError(f"Invalid sketch_train_timestep_mode: {self.sketch_train_timestep_mode}")
        if self.sketch_train_timestep_mode in ["random_all", "group_shared"] and self.sketch_flow_mode != "front":
            raise ValueError(
                f"sketch_train_timestep_mode={self.sketch_train_timestep_mode} is only supported with sketch_flow_mode=front"
            )
        if self.sketch_train_timestep_mode == "lead_aligned" and self.sketch_flow_mode not in ["independent", "sketch_lead"]:
            raise ValueError(
                f"sketch_train_timestep_mode=lead_aligned is only supported with sketch_flow_mode in ['independent', 'sketch_lead']"
            )
        if not (0.0 <= self.sketch_shared_timestep_prob <= 1.0):
            raise ValueError("sketch_shared_timestep_prob must be in [0, 1]")
        if self.sketch_path_loss_weight < 0.0:
            raise ValueError("sketch_path_loss_weight must be non-negative")
        if self.sketch_path_loss_weight > 0.0 and self.sketch_representation != "bspline":
            raise ValueError("sketch_path_loss_weight is only supported for bspline sketches")
        if not (0.0 <= self.sketch_lead_fraction <= 1.0):
            raise ValueError("sketch_lead_fraction must be in [0, 1]")
        for name in ["sketch_front_group_lead", "sketch_front_sketch_lead", "sketch_front_action_lead"]:
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")

        self.format_instruction = functools.partial(
                             generate_policy_prompt,
                             robot_name="Franka Panda",
                             action_space="Delta End-Effector",
                             num_arms="1",
                             prompt_style='minimal')

        self.use_adaln_cond = self.use_adaln_cond
        self.use_readout_token = self.use_readout_token and self.use_adaln_cond
        self.use_second_view = self.use_second_view and self.second_view_key is not None
        self.use_cross_attn = self.use_cross_attn
        self.use_rope = self.use_rope and not self.use_nope
        self.use_nope = self.use_nope and not self.use_rope
        self.vlm_prompt_style = self.vlm_prompt_style
        self.return_act_chunk = False

    def _init_dimensions(self, **kwargs):
        """Initialize model dimensions"""
        for key, value in kwargs.items():
            setattr(self, key, value)

        if self.dit_dim % self.n_heads != 0:
            raise ValueError(f"dit_dim ({self.dit_dim}) must be divisible by n_heads ({self.n_heads})")


    def _setup_vlm(self, vlm_path: str, freeze_vision_tower: bool, freeze_florence: bool):
        """Initialize and configure the Florence-2 VLM"""
        print(f"Loading Florence-2 from {vlm_path}")

        self.vlm = AutoModelForCausalLM.from_pretrained(vlm_path, trust_remote_code=True)

        # Handle parameter freezing
        if freeze_florence:
            for param in self.vlm.parameters():
                param.requires_grad = False
        elif not freeze_vision_tower:
            for param in self.vlm.vision_tower.parameters():
                param.requires_grad = True

        # Setup processor and tokenizer
        self.processor = AutoProcessor.from_pretrained(vlm_path, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer

        self._setup_prompt("<Flow>")

        # Freeze VLM token embeddings after resize_token_embeddings if requested
        if not freeze_florence and getattr(self, "freeze_vlm_embeddings", False):
            for param in self.vlm.get_input_embeddings().parameters():
                param.requires_grad = False
            if hasattr(self.vlm, "language_model") and hasattr(self.vlm.language_model, "shared"):
                for param in self.vlm.language_model.shared.parameters():
                    param.requires_grad = False

        # Remove unnecessary components
        del self.vlm.language_model.model.decoder
        del self.vlm.language_model.lm_head

        # Setup token dropout
        self.vlm_token_dropout = nn.Dropout(self.token_dropout)

        # Pre-VLM Vision Token Selection (LightVLA-style)
        if self.use_pre_vlm_selection:
            vision_dim = self.vlm.config.vision_config.projection_dim

            self.proprio_text_tokenizer = ProprioTextTokenizer(
                vlm_embeddings=self.vlm.get_input_embeddings(),
                vocab_size=self.tokenizer.vocab_size,
                num_bins=self.pre_vlm_num_bins,
                min_value=self.pre_vlm_min_value,
                max_value=self.pre_vlm_max_value,
            )

            self.pre_vlm_selector = PreVLMVisionSelector(
                vision_dim=vision_dim,
                selection_mode=self.pre_vlm_selection_mode,
                use_residual=self.pre_vlm_use_residual,
                gumbel_noise_start=self.pre_vlm_noise_start,
                gumbel_noise_end=self.pre_vlm_noise_end,
            )

            logger.info(
                f"[PreVLMSelection] Enabled: mode={self.pre_vlm_selection_mode}, "
                f"bins={self.pre_vlm_num_bins}"
            )
        else:
            self.proprio_text_tokenizer = None
            self.pre_vlm_selector = None

    def _setup_dit_components(self, **kwargs):
        """Setup DiT model components"""
        # Extract parameters
        dit_dim = kwargs['dit_dim']
        n_heads = kwargs['n_heads']
        n_layers = kwargs['n_layers']
        hidden_dim = kwargs['hidden_dim']
        use_cross_attn = kwargs['use_cross_attn']
        use_rope = kwargs['use_rope']
        use_nope = kwargs['use_nope']

        self.action_encoders = nn.ModuleDict()
        self.action_decoders = nn.ModuleDict()

        self.adaln = nn.ModuleDict() if self.action_type_adaln else None

        # Core components
        self.cond_linear = nn.Linear(hidden_dim, dit_dim, bias=False)
        self.t_embedder = TimestepEmbedder(dit_dim)
        self.cond_norm = RmsNorm(hidden_dim)
        self.frequency_embedder = FreqEmbedder(dit_dim)
        self.action_space_embedder = ActionSpaceEmbedderParameter(dit_dim, max_actions=len(self.action_space_index.action_spaces))
        if self.use_proprio_input:
            history_len = int(getattr(self, "proprio_history_len", 1))
            history_mode = getattr(self, "proprio_history_mode", "tokens")
            if history_len > 1 and history_mode == "summary":
                self.proprio_input_encoder = nn.Sequential(
                    nn.Linear(self.proprio_input_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    RmsNorm(hidden_dim),
                )
                self.proprio_history_encoder = nn.Sequential(
                    nn.Linear((history_len - 1) * self.proprio_input_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    RmsNorm(hidden_dim),
                )
                self.proprio_pos_embed = nn.Parameter(torch.randn(1, 2, hidden_dim) * 0.02)
            else:
                enc_in_dim = self.proprio_input_dim * 2 if history_len > 1 else self.proprio_input_dim
                self.proprio_input_encoder = nn.Sequential(
                    nn.Linear(enc_in_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    RmsNorm(hidden_dim),
                )
                self.proprio_history_encoder = None
                if history_len > 1:
                    self.proprio_pos_embed = nn.Parameter(torch.randn(1, history_len, hidden_dim) * 0.02)
                else:
                    self.proprio_pos_embed = None
        else:
            self.proprio_input_encoder = None
            self.proprio_history_encoder = None
            self.proprio_pos_embed = None


        # Positional encoding if not using ROPE/NOPE
        if not use_rope and not use_nope:
            self.action_pos_embed = nn.Parameter(torch.randn(1, kwargs['act_window_size'], dit_dim) * 0.1)

        # DiT blocks
        self.dit = nn.ModuleList([
            FlowBlock(
                dit_dim, n_heads,
                attn_pdrop=kwargs['attn_pdrop'],
                resid_pdrop=kwargs['resid_pdrop'],
                mlp_pdrop=kwargs['mlp_pdrop'],
                use_cross_attn=use_cross_attn,
                use_rope=use_rope,
                query_seq_len=kwargs['query_seq_len'],
                rope_theta=kwargs['rope_theta'],

            ) for _ in range(n_layers)
        ])

        # Create components per action space
        for action_name, action_idx in self.action_space_index.action_spaces.items():
            input_dim = self.action_space_index.get_action_dim(action_idx)

            # Add encoder/decoder for this action
            self.action_encoders[action_name] =  Mlp(in_features=input_dim, hidden_features=dit_dim, out_features=dit_dim, bias=True)
            self.action_decoders[action_name] = nn.Linear(dit_dim, input_dim).to(self.device)

            if self.action_type_adaln:
                self.adaln[action_name] = SharedAdaLNController(dit_dim, global_conddim=dit_dim, use_cross_attn=use_cross_attn)

        # Sketch encoder/decoder (shared across action types)
        if self.use_sketches:
            self.sketch_encoder = Mlp(
                in_features=self.sketch_dim,
                hidden_features=dit_dim,
                out_features=dit_dim,
                bias=True,
            )
            self.sketch_decoder = nn.Linear(dit_dim, self.sketch_dim)

            num_sketches = self.num_sketch_tokens

            if not use_rope and not use_nope:
                self.sketch_pos_embed = nn.Parameter(
                    torch.randn(1, num_sketches, dit_dim) * 0.1
                )

            # Build and register the block-structured attention mask as a buffer
            # so it moves with the model across devices
            attn_mask = self._build_sketch_attention_mask(
                num_sketches, kwargs['act_window_size']
            )
            self.register_buffer('_sketch_attn_mask', attn_mask, persistent=False)

            normalized_shape = (self.num_sketch_tokens, self.sketch_dim)
            basis_shape = (
                (self.sketch_spline_samples, self.num_sketch_tokens + 1)
                if self.sketch_representation == "bspline"
                else (0, 0)
            )
            phase_shape = (
                (self.sketch_spline_samples,)
                if self.sketch_representation == "bspline"
                else (0,)
            )
            self.register_buffer("sketch_target_min", torch.zeros(normalized_shape), persistent=True)
            self.register_buffer("sketch_target_max", torch.zeros(normalized_shape), persistent=True)
            self.register_buffer("sketch_bspline_basis", torch.zeros(basis_shape), persistent=True)
            self.register_buffer("sketch_bspline_phases", torch.zeros(phase_shape), persistent=True)
            self.register_buffer(
                "sketch_diagnostics_ready",
                torch.tensor(0, dtype=torch.uint8),
                persistent=True,
            )

    def configure_optimizers(self):
        """Configure optimizers and schedulers"""
        # Get parameter groups
        optim_groups = self._get_param_groups()

        # Initialize optimizer
        optimizer = torch.optim.AdamW(
                optim_groups,
                lr=self.optimizer_config.learning_rate,
                betas=self.optimizer_config.betas
            )

        # Initialize scheduler
        scheduler = TriStageLRScheduler(
            optimizer,
            OmegaConf.create(self.lr_scheduler_config)
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1
            }
        }

    def _get_param_groups(self):
        """Get parameter groups for optimizer, with optional differential LR for non-VLM modules."""
        no_decay = ['bias', 'LayerNorm', 'layernorm', 'ln', 'norm']
        base_lr = self.optimizer_config.learning_rate
        wd = self.optimizer_config.transformer_weight_decay
        vlm_wd_cfg = getattr(self, "vlm_weight_decay", None)
        vlm_wd = wd if vlm_wd_cfg is None else float(vlm_wd_cfg)
        dit_scale = float(getattr(self, "dit_lr_scale", 1.0))

        if dit_scale == 1.0 and vlm_wd == wd:
            decay_group = []
            no_decay_group = []
            for name, param in self.named_parameters():
                if param.requires_grad:
                    if any(nd in name.lower() for nd in no_decay):
                        no_decay_group.append(param)
                    else:
                        decay_group.append(param)
            return [
                {"params": decay_group, "weight_decay": wd, "lr": base_lr, "lr_scale": 1.0},
                {"params": no_decay_group, "weight_decay": 0.0, "lr": base_lr, "lr_scale": 1.0},
            ]

        vlm_decay, vlm_no_decay = [], []
        dit_decay, dit_no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = any(nd in name.lower() for nd in no_decay)
            is_vlm = name.startswith("vlm.")
            if is_vlm:
                (vlm_no_decay if is_no_decay else vlm_decay).append(param)
            else:
                (dit_no_decay if is_no_decay else dit_decay).append(param)

        groups = []
        if vlm_decay:
            groups.append({"name": "vlm_decay", "params": vlm_decay, "weight_decay": vlm_wd, "lr": base_lr, "lr_scale": 1.0})
        if vlm_no_decay:
            groups.append({"name": "vlm_no_decay", "params": vlm_no_decay, "weight_decay": 0.0, "lr": base_lr, "lr_scale": 1.0})
        if dit_decay:
            groups.append({"name": "dit_decay", "params": dit_decay, "weight_decay": wd, "lr": base_lr * dit_scale, "lr_scale": dit_scale})
        if dit_no_decay:
            groups.append({"name": "dit_no_decay", "params": dit_no_decay, "weight_decay": 0.0, "lr": base_lr * dit_scale, "lr_scale": dit_scale})
        return groups

    def training_step(self, batch: Dict[str, Dict], batch_idx: int) -> torch.Tensor:
        """Lightning training step"""
        # Get optimizer
        opt = self.optimizers()

        # Compute loss
        total_loss = torch.tensor(0.0, device=self.device)
        # Note: when use_sketches=True, rf_loss returns the joint (action + sketch) loss
        combined_loss = torch.tensor(0.0, device=self.device)
        total_bs = 0

        for modality_scope, dataset_batch in batch.items():
            self.modality_scope = modality_scope
            obs_features = self.encode_observations(dataset_batch)

            # Extract sketch targets
            sketch_targets = None
            if self.use_sketches:
                sketch_targets = dataset_batch.get("sketch_targets", None)
                if sketch_targets is None:
                    raise ValueError(
                        "use_sketches=True but 'sketch_targets' not found in batch. "
                        "Enable datamodule.use_sketches to extract sketch targets."
                    )
                if sketch_targets.shape[1:] != (self.num_sketch_tokens, self.sketch_dim):
                    raise ValueError(
                        "sketch_targets has shape "
                        f"{tuple(sketch_targets.shape[1:])}, expected "
                        f"({self.num_sketch_tokens}, {self.sketch_dim})"
                    )

            loss, losses_dict = self.rf_loss(
                obs_features, dataset_batch["actions"],
                sketch_targets=sketch_targets,
            )
            combined_loss = combined_loss + loss
            total_loss = total_loss + loss
            total_bs = total_bs + len(dataset_batch["actions"])

        total_loss = total_loss / len(batch)

        # Log metrics
        self._log_training_metrics(total_loss, combined_loss, total_bs)

        # Log sketch-specific metrics
        if self.use_sketches and "sketch_loss" in losses_dict:
            self.log("train/sketch_loss", losses_dict["sketch_loss"],
                     on_step=True, on_epoch=True, sync_dist=True, batch_size=total_bs)
            self.log("train/action_only_loss", losses_dict["action_loss"],
                     on_step=True, on_epoch=True, sync_dist=True, batch_size=total_bs)
            if "sketch_path_loss" in losses_dict:
                self.log("train/sketch_path_loss", losses_dict["sketch_path_loss"],
                         on_step=True, on_epoch=True, sync_dist=True, batch_size=total_bs)

        return combined_loss

    def validation_step(self, batch: Dict[str, Dict], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Lightning validation step"""
        output = {}
        with torch.no_grad():
            obs_features = self.encode_observations(batch)
            target_actions = batch[self.target_modality]

            # Generate noise for sampling
            noise_actions = torch.randn_like(target_actions, device=self.device)

            # Sample actions (and sketches if enabled)
            sample_result = self.sample_actions(noise_actions, obs_features, inference=True)
            if self.use_sketches:
                action_pred, sketch_pred = sample_result
            else:
                action_pred = sample_result

            # Compute validation loss
            val_loss = F.mse_loss(action_pred, target_actions)

            # Log metrics
            self._log_validation_metrics(val_loss, val_loss)

            output["validation_loss"] = val_loss / len(batch)
            return output

    def _sample_flow_timestep(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._sample_flow_timesteps((batch_size,), device, dtype)

    def _sample_flow_timesteps(self, shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.sampling_type == "pi_zero":
            alpha, beta = 1.5, 1.0
            t = torch.distributions.Beta(alpha, beta).sample(shape).to(device)
            return t.clamp(max=0.999).to(dtype)
        if self.sampling_type == "ln":
            return torch.sigmoid(torch.randn(shape, device=device)).clamp(max=0.999).to(dtype)
        if self.sampling_type == "uniform":
            eps = 1e-5
            if len(shape) == 1:
                batch_size = shape[0]
                t = (torch.rand(1, device=device) + torch.arange(batch_size, device=device) / batch_size) % (1 - eps)
                return t.to(dtype)
            return (torch.rand(shape, device=device) * (1 - eps)).to(dtype)
        raise NotImplementedError(f"Sampling type {self.sampling_type} not implemented")

    def _sketch_front_leads(self, num_sketches: int, num_actions: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        sketch_rank = torch.arange(num_sketches, device=device, dtype=dtype)
        action_rank = torch.arange(num_actions, device=device, dtype=dtype)
        sketch_den = max(num_sketches - 1, 1)
        action_den = max(num_actions - 1, 1)
        sketch_leads = self.sketch_front_group_lead + self.sketch_front_sketch_lead * (1.0 - sketch_rank / sketch_den)
        action_leads = self.sketch_front_action_lead * (1.0 - action_rank / action_den)
        return sketch_leads, action_leads

    def _sample_action_sketch_timesteps(
            self, batch_size: int, num_sketches: int, num_actions: int,
            device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t_action = self._sample_flow_timestep(batch_size, device, dtype)
        if self.sketch_flow_mode == "shared":
            return t_action, t_action

        if self.sketch_flow_mode == "front":
            if self.sketch_shared_timestep_prob > 0:
                shared_mask = torch.rand(batch_size, device=device) < self.sketch_shared_timestep_prob
            else:
                shared_mask = torch.zeros(batch_size, device=device, dtype=torch.bool)
            shared_action = t_action.unsqueeze(1).expand(-1, num_actions)
            shared_sketch = t_action.unsqueeze(1).expand(-1, num_sketches)
            if self.sketch_train_timestep_mode == "random_all":
                front_action = self._sample_flow_timesteps((batch_size, num_actions), device, dtype)
                front_sketch = self._sample_flow_timesteps((batch_size, num_sketches), device, dtype)
            elif self.sketch_train_timestep_mode == "group_shared":
                front_action = self._sample_flow_timesteps((batch_size, num_actions), device, dtype)
                front_sketch = self._sample_flow_timestep(batch_size, device, dtype).unsqueeze(1).expand(-1, num_sketches)
            else:
                sketch_leads, action_leads = self._sketch_front_leads(num_sketches, num_actions, device, dtype)
                max_lead = torch.cat([sketch_leads, action_leads]).max()
                base = torch.rand(batch_size, 1, device=device, dtype=dtype) * (1.0 + max_lead)
                front_sketch = (base - sketch_leads.unsqueeze(0)).clamp(min=0.0, max=0.999)
                front_action = (base - action_leads.unsqueeze(0)).clamp(min=0.0, max=0.999)
            t_sketch = torch.where(shared_mask.unsqueeze(1), shared_sketch, front_sketch)
            t_action = torch.where(shared_mask.unsqueeze(1), shared_action, front_action)
            return t_action, t_sketch

        if getattr(self, "sketch_train_timestep_mode", "front") == "lead_aligned":
            band = min(1.0, max(2.0 * float(getattr(self, "sketch_lead_fraction", 0.125)), 0.25))
            offset = torch.rand(batch_size, device=device, dtype=dtype) * band
            t_sketch = (t_action - offset).clamp(min=0.0)
        else:
            t_sketch = self._sample_flow_timestep(batch_size, device, dtype)
        if self.sketch_shared_timestep_prob > 0:
            shared_mask = torch.rand(batch_size, device=device) < self.sketch_shared_timestep_prob
            t_sketch = torch.where(shared_mask, t_action, t_sketch)
        return t_action, t_sketch

    def rf_loss(self, cond, actions, sketch_targets=None, dataset_idx=None):
        """
        Compute the rectified flow loss, optionally with joint sketch loss.
        """
        default_dtype = next(self.parameters()).dtype

        if len(actions.shape) == 4:
            actions = actions.squeeze(1)
        b = actions.size(0)
        device = actions.device
        actions = actions.to(default_dtype)

        if self.use_sketches and sketch_targets is not None:
            expected_shape = (self.num_sketch_tokens, self.sketch_dim)
            if sketch_targets.shape[1:] != expected_shape:
                raise ValueError(
                    f"sketch_targets has shape {tuple(sketch_targets.shape[1:])}, expected {expected_shape}"
                )
        num_sketches = self.num_sketch_tokens if self.use_sketches and sketch_targets is not None else 0
        t_action, t_sketch = self._sample_action_sketch_timesteps(b, num_sketches, actions.shape[1], device, default_dtype)

        # Interpolate between actions and noise
        if t_action.dim() == 1:
            texp_a = t_action.view([b] + [1] * (actions.dim() - 1))
        else:
            texp_a = t_action.view(b, actions.shape[1], *([1] * (actions.dim() - 2)))
        z1_actions = torch.randn_like(actions, device=device).to(default_dtype)
        zt_actions = (1 - texp_a) * actions + texp_a * z1_actions

        # Joint sketch path
        if self.use_sketches and sketch_targets is not None:
            sketch_targets = sketch_targets.to(default_dtype).to(device)
            if t_sketch.dim() == 1:
                texp_sketch = t_sketch.view([b] + [1] * (sketch_targets.dim() - 1))
            else:
                texp_sketch = t_sketch.view(b, sketch_targets.shape[1], *([1] * (sketch_targets.dim() - 2)))
            z1_sketches = torch.randn_like(sketch_targets, device=device).to(default_dtype)
            zt_sketches = (1 - texp_sketch) * sketch_targets + texp_sketch * z1_sketches

            # Forward: joint prediction
            vtheta_actions, vtheta_sketches = self.dit_forward(
                zt_actions, t_action, cond, sketch_z=zt_sketches, sketch_t=t_sketch
            )

            # Action loss
            diff_actions = (z1_actions - actions) - vtheta_actions
            loss_actions = (diff_actions ** 2).mean()

            # Sketch loss
            diff_sketches = (z1_sketches - sketch_targets) - vtheta_sketches
            if getattr(self, "mask_zero_sketch_loss", False):
                valid_sketch = (texp_sketch > 1e-3).expand_as(diff_sketches).to(diff_sketches.dtype)
                loss_sketches = ((diff_sketches ** 2) * valid_sketch).sum() / valid_sketch.sum().clamp(min=1.0)
            else:
                loss_sketches = (diff_sketches ** 2).mean()

            # Joint loss
            loss = self.action_loss_weight * loss_actions + self.sketch_loss_weight * loss_sketches

            losses_dict = {
                "loss": loss.item(),
                "action_loss": loss_actions.item(),
                "sketch_loss": loss_sketches.item(),
                "diff_actions_mean": diff_actions.mean().item(),
                "diff_sketches_mean": diff_sketches.mean().item(),
            }
            if self.sketch_path_loss_weight > 0.0:
                clean_sketch_estimate = zt_sketches - texp_sketch * vtheta_sketches
                loss_sketch_path = self._decoded_sketch_path_loss(clean_sketch_estimate, sketch_targets)
                loss = loss + self.sketch_path_loss_weight * loss_sketch_path
                losses_dict["loss"] = loss.item()
                losses_dict["sketch_path_loss"] = loss_sketch_path.item()
        else:
            # Original path (no sketches)
            vtheta = self.dit_forward(zt_actions, t_action, cond)
            diff = (z1_actions - actions) - vtheta
            loss = (diff ** 2).mean()

            losses_dict = {
                "diff_min": diff.min().item(),
                "diff_max": diff.max().item(),
                "diff_mean": diff.mean().item(),
                "loss": loss.item(),
            }

        return loss, losses_dict

    def sample_actions(self, z: torch.Tensor, cond: Dict[str, torch.Tensor], inference: bool=False):
        """
        Sample actions (and optionally sketches) using Euler method.

        Returns:
            If use_sketches: (actions, sketches) tuple
            Otherwise: actions tensor
        """
        steps = self.num_sampling_steps if inference else 5
        b = z.size(0)
        device = z.device
        default_dtype = next(self.parameters()).dtype

        # Integration
        dt = 1.0 / steps
        dt_tensor = torch.tensor([dt] * b, device=device).view([b] + [1]*(z.dim()-1))

        # Initialize sketch noise if using sketches
        if self.use_sketches:
            num_sketches = self.num_sketch_tokens
            sketch_z = torch.randn(b, num_sketches, self.sketch_dim,
                                   device=device, dtype=default_dtype)
            sketch_dt_tensor = torch.tensor([dt] * b, device=device, dtype=default_dtype).view([b, 1, 1])

        # Precompute time-invariant conditioning once (not every DiT step)
        precomputed = self._prepare_dit_cond(cond)

        # Profile DiT sampling total
        if self.profiler is not None:
            import time
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dit_start = time.perf_counter()

        lead = 0
        if self.use_sketches and self.sketch_flow_mode == "sketch_lead":
            lead = int(steps * self.sketch_lead_fraction + 0.5)

        if self.use_sketches and self.sketch_flow_mode == "front":
            sketch_leads, action_leads = self._sketch_front_leads(num_sketches, z.shape[1], device, default_dtype)
            sketch_t_prev = torch.ones((b, num_sketches), device=device, dtype=default_dtype)
            action_t_prev = torch.ones((b, z.shape[1]), device=device, dtype=default_dtype)
            max_lead = torch.cat([sketch_leads, action_leads]).max().item()
            front_steps = max(steps, int(round(steps * (1.0 + max_lead))))
            for i in range(front_steps, 0, -1):
                base_t = (i - 1) / steps
                sketch_t_next = torch.full((b, num_sketches), base_t, device=device, dtype=default_dtype)
                action_t_next = torch.full((b, z.shape[1]), base_t, device=device, dtype=default_dtype)
                sketch_t_next = (sketch_t_next - sketch_leads.unsqueeze(0)).clamp(min=0.0, max=0.999)
                action_t_next = (action_t_next - action_leads.unsqueeze(0)).clamp(min=0.0, max=0.999)
                sketch_dt = (sketch_t_prev - sketch_t_next).view(b, num_sketches, 1)
                action_dt = (action_t_prev - action_t_next).view(b, z.shape[1], 1)
                if torch.any(sketch_dt > 0) or torch.any(action_dt > 0):
                    vc_actions, vc_sketches = self.dit_forward(
                        z, action_t_prev, cond, precomputed=precomputed, sketch_z=sketch_z, sketch_t=sketch_t_prev
                    )
                    z = z - action_dt * vc_actions
                    sketch_z = sketch_z - sketch_dt * vc_sketches
                sketch_t_prev = sketch_t_next
                action_t_prev = action_t_next
        elif self.use_sketches:
            # Each stream takes exactly `steps` Euler updates, offset by `lead` calls.
            for i in range(steps + lead):
                action_step = max(0, i - lead)
                sketch_step = min(i, steps)
                t_action = torch.full((b,), (steps - action_step) / steps, device=device)
                t_sketch = torch.full((b,), (steps - sketch_step) / steps, device=device)
                v_action, v_sketch = self.dit_forward(
                    z, t_action, cond, precomputed=precomputed, sketch_z=sketch_z, sketch_t=t_sketch
                )
                if i >= lead:
                    z = z - dt_tensor * v_action
                if i < steps:
                    sketch_z = sketch_z - sketch_dt_tensor * v_sketch
        else:
            for i in range(steps, 0, -1):
                t_tensor = torch.full((b,), i / steps, device=device)
                vc = self.dit_forward(z, t_tensor, cond, precomputed=precomputed)
                z = z - dt_tensor * vc

        if self.profiler is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dit_total_ms = (time.perf_counter() - dit_start) * 1000
            self.profiler.record_metric("dit_sampling_total", dit_total_ms, "timings")
            self.profiler.record_metric("dit_per_step_avg", dit_total_ms / (steps + lead), "timings")

        if self.use_sketches:
            return z.clamp(-1, 1), sketch_z.clamp(-1, 1)
        return z.clamp(-1, 1)

    def _build_sketch_attention_mask(self, num_sketches: int, num_actions: int) -> torch.Tensor:
        """Build the block-structured attention mask for joint sketch+action DiT.

        Convention: True = BLOCKED (matches FlowerAttention).

        Layout: [sketch_0, ..., sketch_{S-1}, act_0, ..., act_{A-1}]

        Rules:
        - Sketch tokens attend to each other (full or causal), blocked from action tokens
        - Action tokens attend to ALL sketch tokens + causally to other action tokens

        Returns: [T, T] boolean mask where T = S + A.
        """
        S, A = num_sketches, num_actions
        T = S + A

        # Start with everything blocked
        mask = torch.ones(T, T, dtype=torch.bool)

        # Sketch-to-Sketch: unblock
        if self.sketch_attn_mode == "full":
            mask[:S, :S] = False
        else:  # causal among sketches
            for i in range(S):
                mask[i, :i + 1] = False

        if self.sketch_bidirectional_attn:
            mask[:S, S:] = False

        # Action-to-Sketch: full attention (unblock)
        mask[S:, :S] = False

        # Action-to-Action: causal (unblock lower triangle)
        for i in range(A):
            mask[S + i, S:S + i + 1] = False

        return mask

    def set_sketch_diagnostics(self, diagnostics: Dict[str, Any]) -> None:
        values = {
            "sketch_target_min": diagnostics["target_min"],
            "sketch_target_max": diagnostics["target_max"],
            "sketch_bspline_basis": diagnostics["basis"],
            "sketch_bspline_phases": diagnostics["phases"],
        }
        for name, value in values.items():
            destination = getattr(self, name)
            source = torch.as_tensor(value, dtype=destination.dtype, device=destination.device)
            if source.shape != destination.shape:
                raise ValueError(
                    f"Diagnostic {name} has shape {tuple(source.shape)}, expected {tuple(destination.shape)}"
                )
            destination.copy_(source)
        self.sketch_diagnostics_ready.fill_(1)

    def decode_sketch_diagnostics(self, normalized_sketches: torch.Tensor) -> torch.Tensor:
        if not self.sketch_diagnostics_ready:
            raise RuntimeError("Sketch normalization diagnostics are not initialized")
        if normalized_sketches.shape[-2:] != (self.num_sketch_tokens, self.sketch_dim):
            raise ValueError(
                "normalized_sketches has shape "
                f"{tuple(normalized_sketches.shape[-2:])}, expected "
                f"({self.num_sketch_tokens}, {self.sketch_dim})"
            )
        span = self.sketch_target_max - self.sketch_target_min
        decoded = (normalized_sketches + 1.0) * 0.5 * span + self.sketch_target_min
        if self.sketch_representation != "bspline":
            return decoded
        anchor = torch.zeros(
            *decoded.shape[:-2],
            1,
            decoded.shape[-1],
            dtype=decoded.dtype,
            device=decoded.device,
        )
        coefficients = torch.cat([anchor, decoded], dim=-2)
        return torch.einsum("pm,...md->...pd", self.sketch_bspline_basis, coefficients)

    def _decoded_sketch_path_loss(
            self, clean_sketch_estimate: torch.Tensor, sketch_targets: torch.Tensor) -> torch.Tensor:
        if self.sketch_representation != "bspline":
            raise ValueError("Decoded sketch path loss requires bspline sketches")
        estimated_path = self.decode_sketch_diagnostics(clean_sketch_estimate)
        target_path = self.decode_sketch_diagnostics(sketch_targets)
        return F.mse_loss(estimated_path, target_path)

    def _prepare_dit_cond(self, cond_dict: dict) -> dict:
        """
        Precompute time-invariant conditioning for DiT forward passes.
        Called once before the sampling loop to avoid redundant computation.
        """
        default_dtype = next(self.parameters()).dtype

        # Get conditioning information
        cond = cond_dict['features'].to(default_dtype)
        frequency_embeds = cond_dict['frequency_embeds'].squeeze(1).to(default_dtype)
        action_type = cond_dict['action_type'].to(self.device)

        # Project VL features to DiT dimension - Profile VL projection
        if self.profiler is not None:
            with self.profiler.profile("vl_projection"):
                cond_projected = self.cond_linear(self.cond_norm(cond))
        else:
            cond_projected = self.cond_linear(self.cond_norm(cond))

        # Context for DiT cross-attention
        context = cond_projected if self.use_cross_attn else None
        raw_cross_mask = cond_dict.get("attention_mask")
        if raw_cross_mask is not None and self.use_cross_attn:
            cross_attn_mask = raw_cross_mask.to(device=cond.device, dtype=torch.bool)
            if cross_attn_mask.all():
                cross_attn_mask = None
        else:
            cross_attn_mask = None
        cross_attn_kv = (
            [layer.cross_attn.compute_kv(context) for layer in self.dit]
            if self.use_cross_attn and context is not None
            else None
        )

        # Precompute vlm_token for adaln
        if self.use_adaln_cond:
            vlm_token = cond_projected[:, 0, :] if self.use_readout_token else cond_projected.mean(dim=1)
        else:
            vlm_token = None

        return {
            'cond_projected': cond_projected,
            'frequency_embeds': frequency_embeds,
            'frequency_embeds_norm': stateless_norm(frequency_embeds).squeeze(1),
            'action_type': action_type,
            'action_name': cond_dict.get('action_name'),
            'context': context,
            'cross_attn_kv': cross_attn_kv,
            'cross_attn_mask': cross_attn_mask,
            'vlm_token': vlm_token,
        }

    def dit_forward(self, z: torch.Tensor, t: torch.Tensor, cond_dict: dict,
                    precomputed: dict = None, sketch_z: torch.Tensor = None,
                    sketch_t: torch.Tensor = None):
        """
        Forward pass through the DiT blocks.

        Args:
            z: Noisy action tensor [B, act_window_size, action_dim]
            t: Time step tensor [B]
            cond_dict: Conditioning dictionary (used if precomputed is None)
            precomputed: Precomputed time-invariant conditioning from _prepare_dit_cond
            sketch_z: Optional noisy sketch tensor [B, num_sketches, sketch_dim]
            sketch_t: Optional sketch timestep tensor [B] or [B, num_sketches]

        Returns:
            If sketch_z is provided: (action_pred, sketch_pred) tuple
            Otherwise: action_pred tensor
        """
        default_dtype = next(self.parameters()).dtype
        B, t_seq, d = z.shape

        # Use precomputed values if available, otherwise compute them
        if precomputed is not None:
            cond = precomputed['cond_projected']
            frequency_embeds_norm = precomputed['frequency_embeds_norm']
            action_type = precomputed['action_type']
            action_name = precomputed.get('action_name')
            context = precomputed['context']
            cross_attn_kv = precomputed.get('cross_attn_kv')
            cross_attn_mask = precomputed.get('cross_attn_mask')
            vlm_token = precomputed['vlm_token']
        else:
            # Fallback: compute everything (for training or when not using sample_actions)
            cond = cond_dict['features'].to(default_dtype)
            frequency_embeds = cond_dict['frequency_embeds'].squeeze(1).to(default_dtype)
            frequency_embeds_norm = stateless_norm(frequency_embeds).squeeze(1)
            action_type = cond_dict['action_type'].to(self.device)
            action_name = cond_dict.get('action_name')

            # Project VL features
            if self.profiler is not None:
                with self.profiler.profile("vl_projection"):
                    cond = self.cond_linear(self.cond_norm(cond))
            else:
                cond = self.cond_linear(self.cond_norm(cond))

            # Context for DiT cross-attention
            context = cond if self.use_cross_attn else None
            cross_attn_kv = None
            raw_cross_mask = cond_dict.get("attention_mask")
            cross_attn_mask = (
                raw_cross_mask.to(device=cond.device, dtype=torch.bool)
                if raw_cross_mask is not None and self.use_cross_attn
                else None
            )

            # Compute vlm_token
            if self.use_adaln_cond:
                vlm_token = cond[:, 0, :] if self.use_readout_token else cond.mean(dim=1)
            else:
                vlm_token = None

        # Encode actions (depends on z, so always computed)
        if action_name is not None:
            z_encoded = self.action_encoders[action_name](z)
            valid_dims = None
        else:
            z_encoded, valid_dims = self.encode_actions(z, action_type)

        # Handle sketch tokens
        position_ids = None
        if self.use_sketches and sketch_z is not None:
            S = sketch_z.shape[1]
            sketch_encoded = self.sketch_encoder(sketch_z.to(default_dtype))  # [B, S, dit_dim]

            # Independent positional encoding per token type
            if not self.use_rope and not self.use_nope:
                sketch_encoded = sketch_encoded + self.sketch_pos_embed
                z_encoded = z_encoded + self.action_pos_embed[:, :t_seq, :]
            elif self.use_rope:
                position_ids = torch.cat([
                    torch.arange(S, device=z_encoded.device),
                    torch.arange(t_seq, device=z_encoded.device),
                ])

            combined = torch.cat([sketch_encoded, z_encoded], dim=1)  # [B, S+A, dit_dim]

            # Use registered attention mask buffer (already on correct device)
            custom_mask = self._sketch_attn_mask.unsqueeze(0).expand(B, -1, -1)  # [B, T, T]
            use_causal = False  # Custom mask replaces default causal
        else:
            combined = z_encoded
            S = 0
            custom_mask = None
            use_causal = True

            if not self.use_rope and not self.use_nope:
                combined = combined + self.action_pos_embed

        # Time embedding (time-dependent, always computed)
        t_flat = t.reshape(-1)
        action_t_emb = stateless_norm(self.t_embedder(t_flat)).view(B, -1, self.dit_dim)
        if action_t_emb.shape[1] == 1:
            action_t_emb = action_t_emb.expand(-1, t_seq, -1)

        segment_cond = None
        if self.use_sketches and sketch_z is not None and self.sketch_flow_mode != "shared":
            if sketch_t is None:
                sketch_t = t
            sketch_t_emb = stateless_norm(self.t_embedder(sketch_t.reshape(-1))).view(B, -1, self.dit_dim)
            if sketch_t_emb.shape[1] == 1:
                sketch_t_emb = sketch_t_emb.expand(-1, S, -1)
            sketch_cond = sketch_t_emb + frequency_embeds_norm.unsqueeze(1)
            action_cond = action_t_emb + frequency_embeds_norm.unsqueeze(1)
            if self.use_adaln_cond:
                sketch_cond = sketch_cond + vlm_token.unsqueeze(1)
                action_cond = action_cond + vlm_token.unsqueeze(1)
            segment_cond = torch.cat([sketch_cond, action_cond], dim=1)
            combined = combined + segment_cond
            global_cond = segment_cond
        else:
            action_t_emb = action_t_emb[:, 0, :]
            global_time_emb = action_t_emb + frequency_embeds_norm
            if self.use_adaln_cond:
                global_cond = vlm_token + global_time_emb
            else:
                global_cond = global_time_emb

        # Get adaln signals (time-dependent)
        if not self.action_type_adaln:
            global_adaln = self.adaln(global_cond)
        elif action_name is not None:
            global_adaln = self.adaln[action_name](segment_cond if segment_cond is not None else global_cond)
        elif segment_cond is not None:
            global_adaln = self.action_specific_segment_adaln(segment_cond, action_type)
        else:
            global_adaln = self.action_specific_adaln(global_cond, action_type)

        # Process through DiT blocks
        cx = combined
        for layer_idx, layer in enumerate(self.dit):
            cx = layer(
                cx,
                global_cond,
                context=context,
                custom_attn_mask=custom_mask,
                custom_cross_attn_mask=cross_attn_mask,
                is_causal=use_causal,
                global_adaln=global_adaln,
                position_ids=position_ids,
                precomputed_kv=cross_attn_kv[layer_idx] if cross_attn_kv is not None else None,
            )

        # Split and decode
        if self.use_sketches and sketch_z is not None:
            sketch_out = cx[:, :S, :]   # [B, S, dit_dim]
            act_out = cx[:, S:, :]  # [B, A, dit_dim]
            sketch_decoded = self.sketch_decoder(sketch_out)  # [B, S, sketch_dim]
            if action_name is not None:
                act_decoded = self.action_decoders[action_name](act_out)
            else:
                act_decoded = self.decode_actions(act_out, action_type, valid_dims)
            return act_decoded, sketch_decoded
        else:
            if action_name is not None:
                return self.action_decoders[action_name](cx)
            return self.decode_actions(cx, action_type, valid_dims)

    def action_specific_segment_adaln(self, segment_cond: torch.Tensor, action_type: torch.Tensor) -> List[torch.Tensor]:
        default_type = next(self.parameters()).dtype
        batch_size, seq_len, _ = segment_cond.shape
        num_chunks = 9 if self.use_cross_attn else 6
        device = segment_cond.device

        mod_signals = [
            torch.zeros(batch_size, seq_len, self.dit_dim, device=device, dtype=default_type)
            for _ in range(num_chunks)
        ]

        for action_idx in range(len(self.action_space_index.action_spaces)):
            mask = (action_type == action_idx)
            if mask.any():
                action_name = self.action_space_index.get_action_name(action_idx)
                action_mod = self.adaln[action_name](segment_cond)
                for i, signal in enumerate(action_mod):
                    mod_signals[i] = signal

        return mod_signals

    def action_specific_adaln(self, global_cond: torch.Tensor, action_type: torch.Tensor) -> List[torch.Tensor]:
        """
        Generate action-specific AdaLN signals.
        """
        default_type = next(self.parameters()).dtype
        batch_size = global_cond.shape[0]
        num_chunks = 9 if self.use_cross_attn else 6
        device = global_cond.device

        mod_signals = [
            torch.zeros(batch_size, self.dit_dim, device=device, dtype=default_type)
            for _ in range(num_chunks)
        ]

        for action_idx in range(len(self.action_space_index.action_spaces)):
            mask = (action_type == action_idx)
            if mask.any():
                action_name = self.action_space_index.get_action_name(action_idx)
                action_mod = self.adaln[action_name](global_cond)
                for i, signal in enumerate(action_mod):
                    mod_signals[i] = signal

        return mod_signals

    def _setup_prompt(self, prompt_text: str) -> None:
        self.tokenizer.add_special_tokens({'additional_special_tokens': [prompt_text]})
        self.vlm.resize_token_embeddings(len(self.tokenizer))
        self.prompt_token_id = self.tokenizer.convert_tokens_to_ids(prompt_text)
        self.prompt_embeds = self._prompt_snapshot()
        self.register_load_state_dict_post_hook(self._restore_prompt_embedding)

    def _prompt_snapshot(self) -> torch.Tensor:
        weight = self.vlm.get_input_embeddings().weight
        return weight[self.prompt_token_id].detach().clone().view(1, 1, -1)

    def _restore_prompt_embedding(self, module, incompatible_keys) -> None:
        self.prompt_embeds = self._prompt_snapshot()

    def encode_observations(self, batch: Dict) -> torch.Tensor:
        """Encode observations using Florence-2"""
        device = self.device
        default_type = next(self.parameters()).dtype


        embed_tensor = torch.zeros(len(batch["rgb_obs"]['rgb_static']), 1, 1)
        action_type_tensor = torch.ones(len(batch["rgb_obs"]['rgb_static']), self.act_window_size, 7)
        # Process primary image
        image_tensor = batch["rgb_obs"]['rgb_static']
        B, T, C, H, W = image_tensor.shape

        # Extract visual features
        last_image = image_tensor[:, -1, :, :, :]

        if self.use_second_view and not self.training:
            last_image2 = batch["rgb_obs"]['rgb_gripper'][:, -1, :, :, :]
            both_images = torch.cat(
                [last_image.view(-1, C, H, W), last_image2.view(-1, C, H, W)], dim=0
            ).to(device).to(default_type)
            if self.profiler is not None:
                with self.profiler.profile("vision_encoder"):
                    both_features = self.vlm._encode_image(both_images)
            else:
                both_features = self.vlm._encode_image(both_images)
            img1_features = both_features[:B].view(B, -1, both_features.shape[-1])
            img2_features = both_features[B:].view(B, -1, both_features.shape[-1])
            image_features = torch.cat([img1_features, img2_features], dim=1)
            if self.profiler is not None:
                self.profiler.record_tokens("vision_tokens_raw", image_features.shape[1])
        else:
            # Profile vision encoder
            if self.profiler is not None:
                with self.profiler.profile("vision_encoder"):
                    image_features = self.vlm._encode_image(
                        last_image.view(-1, C, H, W).to(device).to(default_type)
                    ).to(default_type)
            else:
                image_features = self.vlm._encode_image(
                    last_image.view(-1, C, H, W).to(device).to(default_type)
                ).to(default_type)

            image_features = image_features.view(B, 1 * image_features.shape[1], -1)

            # Record raw vision token count
            if self.profiler is not None:
                self.profiler.record_tokens("vision_tokens_raw", image_features.shape[1])

            # Process second view if enabled
            if self.use_second_view:
                image2_tensor = batch["rgb_obs"]['rgb_gripper']
                last_image2 = image2_tensor[:, -1, :, :, :]
                if self.profiler is not None:
                    with self.profiler.profile("vision_encoder"):
                        image2_features = self.vlm._encode_image(
                            last_image2.view(-1, C, H, W).to(device).to(default_type)
                        ).to(default_type)
                else:
                    image2_features = self.vlm._encode_image(
                        last_image2.view(-1, C, H, W).to(device).to(default_type)
                    ).to(default_type)
                image2_features = image2_features.view(B, 1 * image2_features.shape[1], -1)
                image_features = torch.cat([image_features, image2_features], dim=1)

                # Update raw vision token count for second view
                if self.profiler is not None:
                    self.profiler.record_tokens("vision_tokens_raw", image_features.shape[1])

        # Get text embeddings (needed for VLM encoder and potentially pre-VLM selection)
        # Profile text embedding
        def _encode_prompts():
            constructed_prompts = self.construct_prompts(batch)
            if (
                not self.training
                and len(constructed_prompts) > 0
                and all(p == constructed_prompts[0] for p in constructed_prompts)
            ):
                cache_key = (constructed_prompts[0], str(device), torch.is_autocast_enabled())
                cached = self._eval_text_cache.get(cache_key)
                if cached is None:
                    cached = self._get_text_embeddings([constructed_prompts[0]], device)
                    self._eval_text_cache[cache_key] = (cached[0].detach(), cached[1].detach())
                    cached = self._eval_text_cache[cache_key]
                return cached[0].expand(B, -1, -1), cached[1].expand(B, -1)
            return self._get_text_embeddings(constructed_prompts, device)

        if self.profiler is not None:
            with self.profiler.profile("text_embed"):
                text_embeds, text_attention_mask = _encode_prompts()
        else:
            text_embeds, text_attention_mask = _encode_prompts()

        # Record text token count
        if self.profiler is not None:
            self.profiler.record_tokens("text_tokens", text_embeds.shape[1])

        # === Pre-VLM Vision Token Selection (LightVLA-style) ===
        # Select vision tokens BEFORE they enter the VLM encoder
        if self.use_pre_vlm_selection and self.pre_vlm_selector is not None:
            selection_mode = self.pre_vlm_selection_mode
            proprio_embeds = None
            selection_text_embeds = None

            # Get proprio embeddings if mode requires them
            if selection_mode in ("proprio", "text_proprio", "ctx_only"):
                if self.proprio_text_tokenizer is None:
                    raise ValueError(
                        f"pre_vlm_selection_mode='{selection_mode}' requires proprio_text_tokenizer"
                    )
                if 'robot_obs' not in batch:
                    raise ValueError(
                        f"pre_vlm_selection_mode='{selection_mode}' requires 'robot_obs' in batch"
                    )
                proprio_history = batch['robot_obs'].to(device).to(default_type)  # [B, H, state_dim]
                proprio_embeds = self.proprio_text_tokenizer(proprio_history)  # [B, H*state_dim, vlm_dim]

            # Get text embeddings for selection if mode requires them
            if selection_mode in ("text", "text_proprio"):
                selection_text_embeds = text_embeds

            # Build query attention mask so padded text tokens don't affect selection.
            query_attention_mask = None
            if selection_mode == "text":
                query_attention_mask = text_attention_mask
            elif selection_mode == "proprio":
                query_attention_mask = torch.ones(
                    (B, proprio_embeds.shape[1]),
                    device=device,
                    dtype=text_attention_mask.dtype,
                )
            elif selection_mode == "text_proprio":
                proprio_query_mask = torch.ones(
                    (B, proprio_embeds.shape[1]),
                    device=device,
                    dtype=text_attention_mask.dtype,
                )
                query_attention_mask = torch.cat([text_attention_mask, proprio_query_mask], dim=1)

            # Profile pre-VLM selection
            if self.profiler is not None:
                with self.profiler.profile("pre_vlm_selection"):
                    image_features, selection_counts, vision_attention_mask = self.pre_vlm_selector(
                        image_features,
                        proprio_embeds=proprio_embeds,
                        text_embeds=selection_text_embeds,
                        query_attention_mask=query_attention_mask,
                        return_mask=True,
                        return_scores=True,
                    )
            else:
                image_features, selection_counts, vision_attention_mask = self.pre_vlm_selector(
                    image_features,
                    proprio_embeds=proprio_embeds,
                    text_embeds=selection_text_embeds,
                    query_attention_mask=query_attention_mask,
                    return_mask=True,
                    return_scores=True,
                )

            # Record vision tokens after pre-VLM selection
            if self.profiler is not None:
                self.profiler.record_tokens("vision_tokens_after_pre_vlm", image_features.shape[1])

            if not hasattr(self, '_pre_vlm_selection_logged'):
                log_parts = [f"[PreVLMSelection] mode={selection_mode}"]
                if proprio_embeds is not None:
                    log_parts.append(f"proprio_embeds: {proprio_embeds.shape}")
                if selection_text_embeds is not None:
                    log_parts.append(f"text_embeds: {selection_text_embeds.shape}")
                log_parts.append(f"selected_vision: {image_features.shape}")
                logger.info(" | ".join(log_parts))
                self._pre_vlm_selection_logged = True

        # Add task prompt and aggregation tokens
        task_prompt = self.prompt_embeds.expand(B, -1, -1).to(image_features.device)

        # If we didn't run the selector, keep all vision tokens.
        if not (self.use_pre_vlm_selection and self.pre_vlm_selector is not None):
            vision_attention_mask = torch.ones(
                (B, image_features.shape[1]),
                device=image_features.device,
                dtype=text_attention_mask.dtype,
            )

        # Merge sequence: [image_features, (optional proprio), task_prompt, text_embeds]
        if (
            self.use_pre_vlm_selection
            and self.pre_vlm_selector is not None
            and selection_mode in ("proprio", "text_proprio", "ctx_only")
        ):
            merged_embeds = torch.cat(
                [
                    image_features,
                    proprio_embeds.to(image_features.device),
                    task_prompt,
                    text_embeds.to(image_features.device),
                ],
                dim=1,
            )

            proprio_attention_mask = torch.ones(
                (B, proprio_embeds.shape[1]),
                device=image_features.device,
                dtype=text_attention_mask.dtype,
            )
        elif (
            getattr(self, "use_proprio_input", False)
            and getattr(self, "proprio_input_encoder", None) is not None
            and "robot_obs" in batch
            and batch["robot_obs"] is not None
        ):
            robot_obs = batch["robot_obs"]
            history_len = int(getattr(self, "proprio_history_len", 1))
            if robot_obs.dim() == 2:
                robot_obs = robot_obs.unsqueeze(1)
            if history_len == 1:
                robot_obs = robot_obs[:, -1:, :]
            elif robot_obs.shape[1] != history_len:
                if robot_obs.shape[1] > history_len:
                    robot_obs = robot_obs[:, -history_len:, :]
                else:
                    pad = robot_obs[:, :1, :].expand(-1, history_len - robot_obs.shape[1], -1)
                    robot_obs = torch.cat([pad, robot_obs], dim=1)
            robot_obs = robot_obs.to(device=image_features.device, dtype=default_type)
            noise_std = float(getattr(self, "proprio_noise_std", 0.0))
            if self.training and noise_std > 0.0:
                scale = torch.full((robot_obs.shape[-1],), noise_std, device=robot_obs.device, dtype=robot_obs.dtype)
                if robot_obs.shape[-1] > 7:
                    scale[7:] = noise_std * 0.1
                robot_obs = robot_obs + torch.randn_like(robot_obs) * scale
            if history_len > 1:
                history_dropout = float(getattr(self, "proprio_history_dropout", 0.0))
                if self.training and history_dropout > 0.0:
                    drop_mask = torch.rand((B, 1, 1), device=robot_obs.device) < history_dropout
                    current_expanded = robot_obs[:, -1:, :].expand_as(robot_obs)
                    robot_obs = torch.where(drop_mask, current_expanded, robot_obs)

                history_mode = getattr(self, "proprio_history_mode", "tokens")
                if history_mode == "summary" and getattr(self, "proprio_history_encoder", None) is not None:
                    curr_token = self.proprio_input_encoder(robot_obs[:, -1, :]).unsqueeze(1)
                    rel_past = (robot_obs[:, :-1, :] - robot_obs[:, -1:, :]).reshape(B, -1)
                    hist_token = self.proprio_history_encoder(rel_past).unsqueeze(1)
                    proprio_tokens = torch.cat([curr_token, hist_token], dim=1)
                else:
                    rel_obs = robot_obs - robot_obs[:, -1:, :]
                    proprio_feats = torch.cat([robot_obs, rel_obs], dim=-1)
                    proprio_tokens = self.proprio_input_encoder(proprio_feats)
                if getattr(self, "proprio_pos_embed", None) is not None:
                    proprio_tokens = proprio_tokens + self.proprio_pos_embed.to(
                        device=proprio_tokens.device, dtype=proprio_tokens.dtype
                    )
            else:
                proprio_tokens = self.proprio_input_encoder(robot_obs[:, -1, :]).unsqueeze(1)
            merged_embeds = torch.cat(
                [
                    image_features,
                    proprio_tokens.to(dtype=image_features.dtype),
                    task_prompt,
                    text_embeds.to(image_features.device),
                ],
                dim=1,
            )
            proprio_attention_mask = torch.ones(
                (B, proprio_tokens.shape[1]),
                device=image_features.device,
                dtype=text_attention_mask.dtype,
            )
        else:
            merged_embeds = torch.cat(
                [
                    image_features,
                    task_prompt,
                    text_embeds.to(image_features.device),
                ],
                dim=1,
            )
            proprio_attention_mask = None

        # Create attention mask (critical: mask out padding tokens)
        vision_attention_mask = vision_attention_mask.to(
            merged_embeds.device, dtype=text_attention_mask.dtype
        )
        task_prompt_attention_mask = torch.ones(
            (B, task_prompt.shape[1]),
            device=merged_embeds.device,
            dtype=text_attention_mask.dtype,
        )
        text_attention_mask = text_attention_mask.to(
            merged_embeds.device, dtype=text_attention_mask.dtype
        )

        if proprio_attention_mask is not None:
            attention_mask = torch.cat(
                [
                    vision_attention_mask,
                    proprio_attention_mask.to(
                        merged_embeds.device, dtype=text_attention_mask.dtype
                    ),
                    task_prompt_attention_mask,
                    text_attention_mask,
                ],
                dim=1,
            )
        else:
            attention_mask = torch.cat(
                [vision_attention_mask, task_prompt_attention_mask, text_attention_mask],
                dim=1,
            )

        # Process through encoder - Profile VLM encoder
        if self.profiler is not None:
            with self.profiler.profile("vlm_encoder"):
                features = self.vlm.get_encoder()(
                    inputs_embeds=merged_embeds,
                    attention_mask=attention_mask
                ).last_hidden_state
        else:
            features = self.vlm.get_encoder()(
                inputs_embeds=merged_embeds,
                attention_mask=attention_mask
            ).last_hidden_state

        # Record VL tokens after VLM
        if self.profiler is not None:
            self.profiler.record_tokens("vl_tokens_after_vlm", features.shape[1])

        # Apply dropout
        features = self.vlm_token_dropout(features)

        # Prepare frequency and action space embeddings
        frequency_embeds = self.frequency_embedder(
            torch.ones_like(embed_tensor).to(device) * 3
        )

        return {
            'features': features,
            'frequency_embeds': frequency_embeds,
            'action_space_embeds': None,
            'action_type': torch.ones_like(action_type_tensor),  # action type is always 1
            'action_name': self._default_action_name,
            'attention_mask': attention_mask,
        }

    def encode_actions(self, z: torch.Tensor, action_type: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode actions using action-specific encoders."""
        default_dtype = next(self.parameters()).dtype
        action_type = action_type.to(self.device)
        batch_size = z.shape[0]
        encoded = torch.zeros(batch_size, z.shape[1], self.dit_dim, device=self.device).to(default_dtype)

        # Track valid dimensions per type
        valid_dims = torch.zeros_like(z).to(default_dtype)

        for action_name, action_idx in self.action_space_index.action_spaces.items():
            mask = (action_type == action_idx)
            if mask.any():
                encoded = self.action_encoders[action_name](z)

        return encoded, valid_dims

    def decode_actions(self, z: torch.Tensor, action_type: torch.Tensor, valid_dims: torch.Tensor) -> torch.Tensor:
        """Decode actions using action-specific decoders."""
        default_dtype = next(self.parameters()).dtype
        batch_size = z.shape[0]
        max_action_dim = self.action_dim
        decoded = torch.zeros(batch_size, z.shape[1], max_action_dim,
                        device=self.device).to(default_dtype)

        for action_name, action_idx in self.action_space_index.action_spaces.items():
            mask = (action_type == action_idx)
            if mask.any():
                action_dim = self.action_space_index.get_action_dim(action_idx)

                pred = self.action_decoders[action_name](z)
                # Only assign to valid dimensions
                decoded = pred
        return decoded

    def forward(self, obs: Dict, goal: Dict) -> torch.Tensor:
        """Predict an action sequence from observations and a language goal."""
        if self.profiler is not None:
            self.profiler.start_step()

        rgb_static = obs["rgb_obs"]['rgb_static']
        rgb_gripper = obs["rgb_obs"]['rgb_gripper']
        batch_size = rgb_static.shape[0]
        raw_lang = goal["lang_text"]
        if isinstance(raw_lang, str):
            lang_text = [raw_lang] * batch_size
        else:
            lang_text = list(raw_lang)

        batch = {
            "rgb_obs": {
                "rgb_static": rgb_static,
                "rgb_gripper": rgb_gripper
            },
            "lang_text": lang_text
        }
        if (self.use_pre_vlm_selection or getattr(self, "use_proprio_input", False)) and "robot_obs" in obs:
            robot_obs = obs["robot_obs"]
            # Wrapper provides [B, state_dim], we need [B, history_len, state_dim]
            if robot_obs.dim() == 2:
                robot_obs = robot_obs.unsqueeze(1)  # [B, 1, state_dim]
            batch["robot_obs"] = robot_obs

        features = self.encode_observations(batch)

        noise = torch.randn(
            len(features['features']),
            self.act_window_size,
            self.action_dim,
            device=features['features'].device
        )

        sample_result = self.sample_actions(noise, features, inference=True)
        if self.use_sketches:
            actions, sketches = sample_result
            self._last_predicted_sketches = sketches  # Store for evaluation/visualization
        else:
            actions = sample_result

        if self.profiler is not None:
            self.profiler.end_step()

        return actions

    def step(self, obs: Dict, goal: Dict) -> torch.Tensor:
        """
        Do one step of inference, handling action chunking.

        Args:
            obs: Dictionary of observations
            goal: Dictionary containing goal info

        Returns:
            Current action prediction
        """
        if self.rollout_step_counter % self.multistep == 0:
            self.pred_action_seq = self(obs, goal)

        if not self.return_act_chunk:
            # Default: return current action (keep 1D/legacy shape for B=1, [B, D] for B>1)
            if self.pred_action_seq.shape[0] == 1:
                current_action = self.pred_action_seq[0, self.rollout_step_counter]
                if len(current_action.shape) == 2:
                    current_action = einops.rearrange(current_action, 'b d -> b 1 d')
            else:
                current_action = self.pred_action_seq[:, self.rollout_step_counter]
        else:
            # Return whole chunk for ALOHA setups
            current_action = self.pred_action_seq

        # Record simulation step for profiling (tracks actual env steps)
        if self.profiler is not None:
            self.profiler.record_simulation_step()

        self.rollout_step_counter += 1
        if self.rollout_step_counter == self.multistep:
            self.rollout_step_counter = 0

        return current_action

    def clear_eval_cache(self):
        """Clear cached eval text embeddings (e.g., when switching weights)."""
        self._eval_text_cache.clear()

    def train(self, mode: bool = True):
        if mode:
            self._eval_text_cache.clear()
        return super().train(mode)

    def reset(self):
        """Reset model state for new subtask."""
        self.rollout_step_counter = 0
        self.pred_action_seq = None
        self.eval()

    def reset_sequence(self):
        """Full reset for new evaluation sequence."""
        self.reset()

    def get_attention_visualization_data(self) -> Optional[dict]:
        """Get attention weights for visualization. Call after forward().

        Returns None if pre-VLM selection is not enabled or no data available.

        Returns a dictionary with:
        - selection_counts: [B, V] normalized selection histogram (how many times each token was selected)
        - num_selected: number of tokens selected
        - num_total: total number of vision tokens
        """
        if not self.use_pre_vlm_selection or self.pre_vlm_selector is None:
            return None
        return self.pre_vlm_selector.get_visualization_data()

    def set_profiler(self, profiler: Optional["FlowerProfiler"]) -> None:
        """
        Attach a profiler for performance measurement.

        Args:
            profiler: FlowerProfiler instance or None to disable
        """
        self.profiler = profiler
        if profiler is not None:
            logger.info("[FLOWERVLA] Profiler attached")

    def on_train_start(self):
        """Convert model to appropriate dtype on training start."""
        # Move core model components to appropriate device/dtype
        self.to(self.device)
        self.vlm.to(self.device)

    def on_fit_start(self):
        diagnostics = getattr(self.trainer.datamodule, "sketch_diagnostics", None)
        if self.use_sketches and diagnostics is not None:
            self.set_sketch_diagnostics(diagnostics)

    def on_train_batch_start(self, batch, batch_idx):
        """
        Update pre-VLM selector's noise schedule based on training progress.

        LightVLA-style: noise starts high (exploration) and decays to near-zero
        (exploitation) following cosine annealing schedule.
        """
        # Update pre-VLM selector's noise schedule
        if self.use_pre_vlm_selection and hasattr(self, 'pre_vlm_selector') and self.pre_vlm_selector is not None:
            if self.trainer.max_steps and self.trainer.max_steps > 0:
                progress = self.global_step / self.trainer.max_steps
            elif self.trainer.max_epochs and self.trainer.max_epochs > 0:
                steps_per_epoch = self.trainer.num_training_batches
                total_steps = self.trainer.max_epochs * steps_per_epoch
                progress = self.global_step / max(total_steps, 1)
            else:
                progress = 0.0

            self.pre_vlm_selector.set_training_progress(progress)

    def on_validation_start(self):
        """Setup before validation starts."""
        self.eval()

    def on_validation_end(self):
        """Cleanup after validation ends."""
        self.train()

    def print_model_parameters(self):
        """Print model parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Total Parameters: {total_params}")

        for name, submodule in self.named_modules():
            if '.' not in name or name.count('.') <= 1:
                submodule_params = sum(p.numel() for p in submodule.parameters())
                if submodule_params > 0:
                    print(f"{name} - Total Params: {submodule_params}")

    def print_encoded_texts(self, batch, device):
        """Print encoded text inputs for debugging."""
        text_embeds = self.vlm.get_input_embeddings()(
            batch[self.goal_modalities][self.lang_modalities[0]]['input_ids'].to(self.device)
        ).to(device).squeeze(1)

        input_ids = batch[self.goal_modalities][self.lang_modalities[0]]['input_ids'][0].squeeze(0).to(self.device)
        input_ids = input_ids.cpu()
        decoded_text = self.processor.tokenizer.decode(input_ids, skip_special_tokens=False)
        print("Original text:", decoded_text)

        decoded_texts = self.processor.tokenizer.batch_decode(text_embeds.cpu(), skip_special_tokens=True)
        print("Encoded texts:")
        for i, text in enumerate(decoded_texts):
            print(f"Sequence {i+1}: {text}")

    def construct_prompts(self, dataset_batch):
        """
        Constructs prompts for Florence-2's encoder to extract task-relevant visual features.

        Args:
            dataset_batch: Dictionary containing task information including language instructions

        Returns:
            text_prompts: List of formatted prompts for encoder conditioning
        """
        language_instruction = dataset_batch["lang_text"]
        text_prompts = []

        for instruction in language_instruction:
            if self.vlm_prompt_style == "default":
                # Original instruction only
                text_prompts.append(self.format_instruction(instruction))

            elif self.vlm_prompt_style == "feature_focused":
                # Focus on extracting visual features relevant for manipulation
                prompt = f"<od>{instruction}</od><grounding>identify objects and spatial relationships for robotic manipulation</grounding>"
                text_prompts.append(prompt)

            elif self.vlm_prompt_style == "state_oriented":
                # Focus on extracting state-relevant features
                prompt = f"<od>{instruction}</od><referring_expression_segmentation>locate objects and regions for manipulation</referring_expression_segmentation>"
                text_prompts.append(prompt)

            else:
                raise ValueError(f"Unknown prompt style: {self.vlm_prompt_style}")


        return text_prompts

    def _get_text_embeddings(self, text, device):
        """Get text embeddings (and attention mask) for VLM encoder."""
        text_inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(device)

        text_embeds = self.vlm.get_input_embeddings()(text_inputs["input_ids"])
        text_attention_mask = text_inputs["attention_mask"]
        return text_embeds, text_attention_mask

    def _log_training_metrics(self, total_loss, action_loss, total_bs):
        """
        Log training metrics
        Args:
            total_loss: Total loss value
            action_loss: Action-specific loss value
            total_bs: Total batch size
        """
        self.log("train/action_loss", action_loss, on_step=False, on_epoch=True,
                sync_dist=True, batch_size=total_bs)
        self.log("train/total_loss", total_loss, on_step=False, on_epoch=True,
                sync_dist=True, batch_size=total_bs)

        # Log pre-VLM selection compression ratio
        if (self.use_pre_vlm_selection and
            hasattr(self, 'pre_vlm_selector') and
            self.pre_vlm_selector is not None and
            hasattr(self.pre_vlm_selector, '_last_compression_ratio')):
            self.log("train/pre_vlm_compression_ratio", self.pre_vlm_selector._last_compression_ratio,
                    on_step=True, on_epoch=False, sync_dist=False)
            self.log("train/pre_vlm_tokens_selected", self.pre_vlm_selector._last_num_selected,
                    on_step=True, on_epoch=False, sync_dist=False)

            # Log diagnostic metrics (computed every 100 steps)
            if hasattr(self.pre_vlm_selector, '_diagnostics') and self.pre_vlm_selector._diagnostics:
                for key, value in self.pre_vlm_selector._diagnostics.items():
                    self.log(f"train/{key}", value, on_step=True, on_epoch=False, sync_dist=False)
                # Clear diagnostics after logging to avoid re-logging stale values
                self.pre_vlm_selector._diagnostics = {}

    def _log_validation_metrics(self, pred_loss, val_total_act_loss_pp):
        """
        Log validation metrics
        Args:
            pred_loss: Prediction loss value (scalar)
            val_total_act_loss_pp: Total validation action loss per prediction
        """
        # Log per-modality action loss
        self.log(
            f"val_act/{self.modality_scope}_act_loss_pp",
            pred_loss,
            sync_dist=True
        )

        # Log average action loss across modalities
        try:
            n_modalities = len(self.trainer.datamodule.modalities)
        except AttributeError:
            n_modalities = 1  # Default if modalities not available

        self.log(
            "val_act/action_loss",
            val_total_act_loss_pp / n_modalities,
            sync_dist=True
        )
