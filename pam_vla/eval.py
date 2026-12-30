"""Evaluate a PAM-VLA export or training checkpoint on LIBERO-10 with Python or torchrun."""

import argparse
import json
import os
from pathlib import Path
import random
import sys

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from safetensors.torch import load_file


def _configure_runtime(repo_dir: Path = None) -> None:
    if repo_dir is None:
        repo_dir = Path(__file__).resolve().parent
    for extra in (repo_dir, repo_dir / 'LIBERO', repo_dir / 'calvin_env'):
        extra_str = str(extra)
        if extra.is_dir() and extra_str not in sys.path:
            sys.path.insert(0, extra_str)

    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    if '__EGL_VENDOR_LIBRARY_FILENAMES' not in os.environ:
        for base in (repo_dir / '.venv' / 'nvidia-egl', Path(sys.prefix) / 'nvidia-egl'):
            if base.is_dir():
                matches = sorted(base.glob('*/10_nvidia.json'))
                if matches:
                    os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(matches[0])
                    break

    if 'LIBERO_CONFIG_PATH' not in os.environ and not (Path.home() / '.libero' / 'config.yaml').is_file():
        bundled = Path(sys.prefix) / 'libero'
        if (bundled / 'config.yaml').is_file():
            os.environ['LIBERO_CONFIG_PATH'] = str(bundled)
        else:
            cache_base = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
            cfg_dir = cache_base / 'pam_vla' / 'libero'
            cfg_dir.mkdir(parents=True, exist_ok=True)
            libero_root = repo_dir / 'LIBERO' / 'libero' / 'libero'
            dataset_root = os.environ.get('PAM_LIBERO_DATASET_ROOT', '/datasets/libero/datasets')
            cfg_file = cfg_dir / 'config.yaml'
            if not cfg_file.is_file():
                cfg_file.write_text(
                    f"benchmark_root: {libero_root}\n"
                    f"bddl_files: {libero_root / 'bddl_files'}\n"
                    f"init_states: {libero_root / 'init_files'}\n"
                    f"datasets: {dataset_root}\n"
                    f"assets: {libero_root / 'assets'}\n"
                )
            os.environ['LIBERO_CONFIG_PATH'] = str(cfg_dir)


def seed_sampling(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_transforms(checkpoint: Path):
    if checkpoint.is_file() and checkpoint.suffix == '.ckpt':
        from flower.evaluation.utils import _find_hydra_config

        config = OmegaConf.load(_find_hydra_config(checkpoint))
        model = hydra.utils.instantiate(config.model)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        raw_state = payload.get('state_dict', payload)
        ema_weights = payload.get('callbacks', {}).get('EMA', {}).get('ema_weights')
        if ema_weights is not None:
            state_keys = list(raw_state.keys())
            if len(ema_weights) != len(state_keys):
                raise ValueError(
                    f'EMA weights count ({len(ema_weights)}) != state_dict count ({len(state_keys)})'
                )
            state_dict = dict(zip(state_keys, ema_weights))
        else:
            state_dict = raw_state
        model.load_state_dict(state_dict, strict=True)
        val_transforms = hydra.utils.instantiate(config.datamodule.transforms.val)
        return model, val_transforms, checkpoint

    folder = checkpoint if checkpoint.is_dir() else checkpoint.parent
    weights = folder / 'model.safetensors' if checkpoint.is_dir() else checkpoint
    config = OmegaConf.load(folder / 'config.yaml')
    model = hydra.utils.instantiate(config.model)
    model.load_state_dict(load_file(weights), strict=True)
    val_transforms = hydra.utils.instantiate(config.datamodule.transforms.val)
    return model, val_transforms, weights


def evaluate(args, rank, world_size):
    torch.set_float32_matmul_precision('medium')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_sampling(args.seed)
    model, val_transforms, weights = load_model_and_transforms(args.checkpoint)
    model.num_sampling_steps = args.steps
    model.sketch_lead_fraction = args.lead
    model.multistep = args.multistep
    model.cuda().eval()
    seed_sampling(args.seed)

    with hydra.initialize_config_dir(config_dir=str(Path(__file__).resolve().parent / 'conf')):
        cfg = hydra.compose(config_name='pam_libero10_v22')
    runner = hydra.utils.instantiate(cfg.callbacks.rollout_lh)
    runner.device = model.device
    runner.eval_seed = args.seed
    runner.transforms = val_transforms
    from flower.rollout.libero_rollout import gather_results

    # gather_results averages rank success rates, so ranks need equal episode counts.
    if runner.n_eval % world_size:
        raise ValueError(f'GPU count must divide {runner.n_eval} episodes per task.')
    rates = gather_results(runner.evaluate_policy(model))
    if rank == 0:
        successes = {
            runner.task_names[idx]: round(rate * runner.n_eval)
            for idx, rate in zip(runner.all_tasks, rates)
        }
        episodes = runner.n_eval * len(successes)
        solved = sum(successes.values())
        results = {
            'checkpoint': str(weights.resolve()), 'seed': args.seed, 'world_size': world_size,
            'num_sampling_steps': args.steps, 'sketch_lead_fraction': args.lead,
            'multistep': args.multistep, 'episodes_per_task': runner.n_eval,
            'task_successes': successes, 'episodes': episodes, 'successes': solved,
            'success_rate': solved / episodes,
        }
        (args.output_dir / 'eval_log.json').write_text(json.dumps(results, indent=2) + '\n')
        print(f'LIBERO-10: {solved}/{episodes} ({solved / episodes:.2%})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--checkpoint', type=Path, required=True)
    parser.add_argument('-o', '--output_dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--lead', type=float, help='Sketch lead fraction (default: 0.125 for 12 steps, otherwise 0)')
    parser.add_argument('--multistep', type=int, default=10)
    args = parser.parse_args()
    if args.lead is None:
        args.lead = 0.125 if args.steps == 12 else 0.0
    if args.steps < 1 or not 0 <= args.lead <= 1 or not 1 <= args.multistep <= 10:
        parser.error('Expected steps >= 1, lead in [0, 1], and multistep in [1, 10].')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _configure_runtime()
    from flower.training_libero import configure_egl_device

    configure_egl_device()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    if world_size > 1:
        dist.init_process_group('gloo')
    try:
        evaluate(args, int(os.environ.get('RANK', 0)), world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
