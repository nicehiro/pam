if __name__ == "__main__":
    import os
    import pathlib
    import sys

    root_dir = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(root_dir)
    os.chdir(root_dir)

import copy
import os
import pathlib
import random
import warnings

import hydra
import numpy as np
import torch
import tqdm
import wandb
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.policy.diffusion_transformer_hybrid_image_policy import (
    DiffusionTransformerHybridImagePolicy,
)
from diffusion_policy.workspace.base_workspace import BaseWorkspace

OmegaConf.register_new_resolver("eval", eval, replace=True)


class CheckpointRNGState:
    def __init__(self):
        self.state = None

    def state_dict(self):
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def load_state_dict(self, state_dict):
        self.state = state_dict

    def restore(self):
        if self.state is None:
            return False
        random.setstate(self.state["python"])
        np.random.set_state(self.state["numpy"])
        torch.set_rng_state(self.state["torch"])
        if self.state["cuda"] is not None:
            torch.cuda.set_rng_state_all(self.state["cuda"])
        return True


class TrainPamJointTransformerWorkspace(BaseWorkspace):
    include_keys = ["global_step", "epoch"]

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model: DiffusionTransformerHybridImagePolicy = hydra.utils.instantiate(
            cfg.policy
        )
        self.ema_model: DiffusionTransformerHybridImagePolicy = None
        self.ema: EMAModel = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)
            self.ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)
        self.optimizer = self.model.get_optimizer(**cfg.optimizer)
        self.rng_state = CheckpointRNGState()
        self.global_step = 0
        self.epoch = 0

    @staticmethod
    def _loss_components(policy, loss):
        components = getattr(policy, "loss_components", None)
        if components:
            return {
                name: value.detach() if torch.is_tensor(value) else value
                for name, value in components.items()
            }
        return {"action_loss": loss.detach(), "total_loss": loss.detach()}

    @staticmethod
    def _sampling_metrics(policy, batch, result):
        metrics = {
            "train_action_mse_error": torch.nn.functional.mse_loss(
                result["action_pred"], batch["action"]
            ).item()
        }
        if "sketch_coeff_normalized" not in result:
            return metrics

        target_coefficients = policy.normalizer["plan"].normalize(
            batch["sketch_coeff"]
        )
        path_error = result["sketch_path_relative"] - batch["sketch_path"]
        metrics.update(
            {
                "train_sketch_coefficient_mse_normalized": (
                    torch.nn.functional.mse_loss(
                        result["sketch_coeff_normalized"], target_coefficients
                    ).item()
                ),
                "train_sketch_path_rmse": (
                    torch.sqrt(torch.mean(path_error**2)).item()
                ),
                "train_sketch_endpoint_error": (
                    torch.mean(torch.linalg.vector_norm(path_error[:, -1], dim=-1)).item()
                ),
                "model_parameter_count": sum(
                    parameter.numel() for parameter in policy.parameters()
                ),
            }
        )
        return metrics

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        resumed = False
        legacy_ema_state = False
        if cfg.training.resume:
            checkpoint_path = self.get_checkpoint_path()
            if checkpoint_path.is_file():
                print(f"Resuming from checkpoint {checkpoint_path}")
                payload = self.load_checkpoint(path=checkpoint_path)
                resumed = True
                legacy_ema_state = (
                    self.ema is not None and "ema" not in payload["state_dicts"]
                )
                self.epoch += 1
                self.global_step += 1

        dataset = hydra.utils.instantiate(cfg.task.dataset)
        if not isinstance(dataset, (BaseImageDataset, BaseLowdimDataset)):
            raise TypeError("task.dataset must be an image or low-dimensional dataset")
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)
        normalizer = dataset.get_normalizer()
        self.model.set_normalizer(normalizer)
        if self.ema_model is not None:
            self.ema_model.set_normalizer(normalizer)

        train_steps_per_epoch = len(train_dataloader)
        if cfg.training.max_train_steps is not None:
            train_steps_per_epoch = min(
                train_steps_per_epoch, cfg.training.max_train_steps
            )
        lr_num_epochs = cfg.training.get("lr_num_epochs", cfg.training.num_epochs)
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                train_steps_per_epoch * lr_num_epochs
            )
            // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1,
        )
        if legacy_ema_state:
            warnings.warn(
                "Checkpoint lacks EMA schedule state; inferring it from global_step"
            )
            self.ema.optimization_step = self.global_step

        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner, output_dir=self.output_dir
        )
        if not isinstance(env_runner, (BaseImageRunner, BaseLowdimRunner)):
            raise TypeError("task.env_runner must be an image or low-dimensional runner")
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging,
        )
        wandb.config.update({"output_dir": self.output_dir})
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"),
            **cfg.checkpoint.topk,
        )

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)
        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
        if resumed and not self.rng_state.restore():
            warnings.warn("Checkpoint lacks RNG state; random streams restarted")

        log_path = os.path.join(self.output_dir, "logs.json.txt")
        try:
            with JsonLogger(log_path) as json_logger:
                for _ in range(self.epoch, cfg.training.num_epochs):
                    step_log = {}
                    train_components = {}
                    self.model.train()
                    self.optimizer.zero_grad()
                    with tqdm.tqdm(
                        train_dataloader,
                        desc=f"Training epoch {self.epoch}",
                        leave=False,
                        mininterval=cfg.training.tqdm_interval_sec,
                    ) as progress:
                        for batch_idx, batch in enumerate(progress):
                            batch = dict_apply(
                                batch, lambda value: value.to(device, non_blocking=True)
                            )
                            if train_sampling_batch is None:
                                train_sampling_batch = batch
                            raw_loss = self.model.compute_loss(batch)
                            (raw_loss / cfg.training.gradient_accumulate_every).backward()
                            is_last_batch = batch_idx == len(train_dataloader) - 1
                            should_step = (
                                (batch_idx + 1) % cfg.training.gradient_accumulate_every == 0
                                or is_last_batch
                            )
                            if should_step:
                                self.optimizer.step()
                                self.optimizer.zero_grad()
                                lr_scheduler.step()
                                if self.ema is not None:
                                    self.ema.step(self.model)

                            components = self._loss_components(self.model, raw_loss)
                            for name, value in components.items():
                                train_components.setdefault(name, []).append(float(value))
                            raw_loss_cpu = raw_loss.item()
                            progress.set_postfix(loss=raw_loss_cpu, refresh=False)
                            step_log = {
                                "train_loss": raw_loss_cpu,
                                **{
                                    f"train/{name}": float(value)
                                    for name, value in components.items()
                                },
                                "global_step": self.global_step,
                                "epoch": self.epoch,
                                "lr": lr_scheduler.get_last_lr()[0],
                            }
                            if not is_last_batch:
                                wandb_run.log(step_log, step=self.global_step)
                                json_logger.log(step_log)
                                self.global_step += 1
                            if (
                                cfg.training.max_train_steps is not None
                                and batch_idx >= cfg.training.max_train_steps - 1
                            ):
                                break

                    for name, values in train_components.items():
                        step_log[f"train/{name}"] = float(np.mean(values))
                    step_log["train_loss"] = step_log["train/total_loss"]

                    policy = self.ema_model if self.ema_model is not None else self.model
                    policy.eval()
                    if self.epoch % cfg.training.rollout_every == 0:
                        step_log.update(env_runner.run(policy))

                    if self.epoch % cfg.training.val_every == 0:
                        val_components = {}
                        with torch.no_grad():
                            for batch_idx, batch in enumerate(val_dataloader):
                                batch = dict_apply(
                                    batch,
                                    lambda value: value.to(device, non_blocking=True),
                                )
                                val_loss = policy.compute_loss(batch)
                                components = self._loss_components(policy, val_loss)
                                for name, value in components.items():
                                    val_components.setdefault(name, []).append(float(value))
                                if (
                                    cfg.training.max_val_steps is not None
                                    and batch_idx >= cfg.training.max_val_steps - 1
                                ):
                                    break
                        for name, values in val_components.items():
                            step_log[f"val/{name}"] = float(np.mean(values))
                        step_log["val_loss"] = step_log["val/total_loss"]
                        step_log["val_action_loss"] = step_log["val/action_loss"]

                    if self.epoch % cfg.training.sample_every == 0:
                        with torch.no_grad():
                            result = policy.predict_action(train_sampling_batch["obs"])
                            step_log.update(
                                self._sampling_metrics(
                                    policy, train_sampling_batch, result
                                )
                            )

                    if self.epoch % cfg.training.checkpoint_every == 0:
                        if cfg.checkpoint.save_last_ckpt:
                            self.save_checkpoint()
                        if cfg.checkpoint.save_last_snapshot:
                            self.save_snapshot()
                        metrics = {
                            key.replace("/", "_"): value
                            for key, value in step_log.items()
                        }
                        topk_path = topk_manager.get_ckpt_path(metrics)
                        if topk_path is not None:
                            self.save_checkpoint(path=topk_path)

                    wandb_run.log(step_log, step=self.global_step)
                    json_logger.log(step_log)
                    self.global_step += 1
                    self.epoch += 1
        finally:
            if self._saving_thread is not None:
                self._saving_thread.join()
            if hasattr(env_runner, "env") and hasattr(env_runner.env, "close"):
                env_runner.env.close()
            wandb_run.finish()


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg):
    workspace = TrainPamJointTransformerWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
