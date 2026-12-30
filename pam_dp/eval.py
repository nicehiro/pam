"""Evaluate a PAM-DP PushT export or a trusted training checkpoint."""

import json
from pathlib import Path
import random

import click
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
from safetensors.torch import load_file
import torch
import wandb


PUSHT_CONFIGS = {
    'DiffusionTransformerBSplineSketchLowdimPolicy': 'train_pusht_state_sketch_df_ddpm100_paperhp',
    'DiffusionTransformerBSplineSketchImagePolicy': 'train_pusht_sketch_df_ddpm100_paperhp',
}


def load_policy(checkpoint, output_dir):
    if checkpoint.suffix == '.ckpt' and checkpoint.is_file():
        payload = torch.load(checkpoint, map_location='cpu', pickle_module=dill)
        cfg = payload['cfg']
        workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(output_dir))
        workspace.load_payload(payload)
        policy = workspace.ema_model if cfg.training.use_ema else workspace.model
        return policy, cfg.task.env_runner

    weights = checkpoint / 'model.safetensors' if checkpoint.is_dir() else checkpoint
    policy_cfg = OmegaConf.load(weights.with_name('config.yaml'))
    name = policy_cfg._target_.rsplit('.', 1)[-1]
    if name not in PUSHT_CONFIGS:
        raise click.ClickException(f'Unsupported PushT policy: {name}')
    config_dir = Path(__file__).resolve().parent / 'diffusion_policy' / 'config'
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(config_name=PUSHT_CONFIGS[name])
    policy = hydra.utils.instantiate(policy_cfg)
    policy.load_state_dict(load_file(weights), strict=True)
    return policy, cfg.task.env_runner


def configure_sampler(policy, sampler, steps, lead):
    is_lowdim = type(policy).__name__ == 'DiffusionTransformerBSplineSketchLowdimPolicy'
    if steps is None:
        if sampler == 'ddim':
            steps = 16 if is_lowdim else 8
        else:
            steps = int(policy.noise_scheduler.config.num_train_timesteps)
    if steps < 1:
        raise click.ClickException('Expected --steps >= 1.')
    if lead is None:
        lead = 0.125 if (sampler == 'ddim' and steps == 16) else 0.0
    if not 0.0 <= lead <= 1.0:
        raise click.ClickException('Expected --lead in [0, 1].')

    if sampler == 'ddim':
        sched = policy.noise_scheduler.config
        policy.noise_scheduler = DDIMScheduler(
            num_train_timesteps=sched.num_train_timesteps,
            beta_start=sched.beta_start,
            beta_end=sched.beta_end,
            beta_schedule=sched.beta_schedule,
            clip_sample=sched.clip_sample,
            prediction_type=sched.prediction_type,
            set_alpha_to_one=True,
            steps_offset=0,
        )
    policy.num_inference_steps = steps
    if hasattr(policy, 'sketch_lead'):
        policy.sketch_lead = lead
    return steps, lead


@click.command()
@click.option('-c', '--checkpoint', type=click.Path(exists=True, path_type=Path), required=True,
              help='Export directory, model.safetensors, or training .ckpt file.')
@click.option('-o', '--output_dir', type=click.Path(path_type=Path), required=True)
@click.option('-d', '--device', default='cuda:0', show_default=True)
@click.option('--seed', type=int, default=42, show_default=True, help='Policy sampling seed.')
@click.option('--sampler', type=click.Choice(['ddim', 'ddpm']), default='ddim', show_default=True,
              help='Denoising sampler (deterministic DDIM rebuilt from trained schedule, or DDPM).')
@click.option('--steps', type=int, default=None,
              help='Inference denoising steps (default: 16 for state DDIM, 8 for image DDIM, 100 for DDPM).')
@click.option('--lead', type=float, default=None,
              help='Sketch lead fraction in [0, 1] (default: 0.125 for 16-step DDIM, otherwise 0.0).')
def main(checkpoint, output_dir, device, seed, sampler, steps, lead):
    output_dir.mkdir(parents=True, exist_ok=True)
    policy, runner_cfg = load_policy(checkpoint, output_dir)
    steps, lead = configure_sampler(policy, sampler, steps, lead)
    runner = hydra.utils.instantiate(runner_cfg, output_dir=str(output_dir))
    try:
        policy.to(device).eval()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        results = runner.run(policy)
    finally:
        runner.env.close()

    log = {
        'checkpoint': str(checkpoint.resolve()),
        'seed': seed,
        'sampler': sampler,
        'num_inference_steps': steps,
        'sketch_lead': float(getattr(policy, 'sketch_lead', 0.0)),
        'lead_steps': int(policy.lead_steps(steps)) if hasattr(policy, 'lead_steps') else 0,
    }
    for key, value in results.items():
        log[key] = value._path if isinstance(value, wandb.Video) else float(value)
    (output_dir / 'eval_log.json').write_text(json.dumps(log, indent=2, sort_keys=True) + '\n')
    click.echo(
        f"PushT ({sampler}, steps={steps}, lead={lead}): "
        f"{log['test/mean_score']:.6f} ({runner_cfg.n_test} episodes)"
    )


if __name__ == '__main__':
    main()
