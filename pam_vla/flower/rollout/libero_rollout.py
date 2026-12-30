import contextlib
from functools import partial
import logging
import multiprocessing
import os
import random
import time
import gc
from typing import Any, Dict, List, Optional, Union

import hydra
from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf
import numpy as np
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
import torch.distributed as dist
from libero.libero import benchmark, get_libero_path
from libero.libero.benchmark import get_benchmark
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv, DummyVectorEnv
from libero.libero.envs.venv import (
    CloudpickleWrapper,
    SubprocEnvWorker,
    _setup_buf,
    _worker,
)
from libero.lifelong.utils import get_task_embs

from flower.evaluation.multistep_sequences import get_sequences


log_print = logging.getLogger(__name__)


def _make_offscreen_env(env_args: Dict[str, Any]) -> OffScreenRenderEnv:
    return OffScreenRenderEnv(**env_args)


class _SpawnSubprocEnvWorker(SubprocEnvWorker):
    """Subprocess worker that always uses the 'spawn' start method so child
    processes do not inherit parent CUDA or EGL contexts."""

    def __init__(self, env_fn, share_memory: bool = False) -> None:
        ctx = multiprocessing.get_context("spawn")
        self.parent_remote, self.child_remote = ctx.Pipe()
        self.share_memory = share_memory
        self.buffer = None
        if self.share_memory:
            dummy = env_fn()
            obs_space = dummy.observation_space
            dummy.close()
            del dummy
            self.buffer = _setup_buf(obs_space)
        args = (
            self.parent_remote,
            self.child_remote,
            CloudpickleWrapper(env_fn),
            self.buffer,
        )
        self.process = ctx.Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        super(SubprocEnvWorker, self).__init__(env_fn)


class _SpawnSubprocVectorEnv(SubprocVectorEnv):
    """SubprocVectorEnv backed by 'spawn' workers with parallel set_init_state."""

    def __init__(self, env_fns, **kwargs: Any) -> None:
        def worker_fn(fn):
            return _SpawnSubprocEnvWorker(fn, share_memory=False)

        super(SubprocVectorEnv, self).__init__(env_fns, worker_fn, **kwargs)

    def set_init_state(
        self,
        init_state: Optional[Union[int, List[int], np.ndarray]] = None,
        id: Optional[Union[int, List[int], np.ndarray]] = None,
        **kwargs: Any,
    ):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        for j, i in enumerate(id):
            self.workers[i].parent_remote.send(["set_init_state", init_state[j]])
        obs_list = [self.workers[i].parent_remote.recv() for i in id]
        return np.stack(obs_list)

    def close(self) -> None:
        if self.is_closed:
            return
        for w in self.workers:
            if not w.is_closed:
                try:
                    w.parent_remote.send(["close", None])
                except (BrokenPipeError, EOFError, OSError):
                    pass
        for w in self.workers:
            if not w.is_closed:
                try:
                    w.parent_remote.recv()
                except (BrokenPipeError, EOFError, OSError, ConnectionResetError):
                    pass
                w.process.join(timeout=5)
                if w.process.is_alive():
                    w.process.terminate()
                w.is_closed = True
        self.is_closed = True


def log_rank_0(*args, **kwargs):
    # when using ddp, only log with rank 0 process
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return
    log_print.info(*args, **kwargs)


def divide_across_ranks(elements, world_size, rank):
    """
    Divide a number across subprocesses in multiprocessing.
    Example: distribute 4 elements in a world of size 3
    rank 0->2, rank 1->1, rank 2->1
    """
    assert rank < world_size
    rest = lambda n, w, i: 1 if n % w > i else 0
    return elements // world_size + rest(elements, world_size, rank)



def sequences_for_rank(num_sequences):
    """
    When using ddp, determine how many sequences every process should evaluate.
    """
    rank = dist.get_rank()
    ws = dist.get_world_size()
    num_seq_per_gpu = divide_across_ranks(num_sequences, ws, rank)
    num_workers = multiprocessing.cpu_count() // ws
    print(num_workers)
    print(num_seq_per_gpu)
    print(ws)
    print(rank)
    sequences = get_sequences(num_sequences, num_workers=num_workers)

    print(f"Type of sequences: {type(sequences)}")
    print(f"Length of sequences: {len(sequences)}")
    print(f"First few elements of sequences: {sequences[:5]}")

    def manual_split(seq, n):
        avg = len(seq) // n
        remain = len(seq) % n
        last = 0
        results = []
        for _ in range(n):
            step = avg + (1 if remain > 0 else 0)
            results.append(seq[last:last+step])
            last += step
            remain -= 1
        return results

    try:
        sequences_np = np.array(sequences)
    except Exception as e:
        print(f"Exception when converting to numpy array: {e}")

    return manual_split(get_sequences(num_sequences, num_workers=num_workers), ws)[rank][:num_seq_per_gpu]


def gather_results(local_results):
    """
    Collect eval results from all processes and average them.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return local_results
    world_size = torch.distributed.get_world_size()
    print(f"Gathering results from {world_size} GPUs...")  # Logging the number of GPUs

    # Log local results
    print(f"Local results before gathering: {local_results}")

    results = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(results, local_results)

    # Check that all lists have the same length
    if not all(len(lst) == len(local_results) for lst in results):
        raise ValueError("All result lists must have the same length")

    # Calculate the average of each corresponding element
    averaged_results = [sum(values) / world_size for values in zip(*results)]

    # Log and return the averaged results
    print(f"Averaged results: {averaged_results}")
    return averaged_results


def get_video_tag(i):
    if dist.is_available() and dist.is_initialized():
        i = i * dist.get_world_size() + dist.get_rank()
    return f"_long_horizon/sequence_{i}"



class RolloutLibero(Callback):
    """
    A class for performing rollouts during validation step.
    """

    def __init__(
        self,
        benchmark_name,
        env_cfg,
        skip_epochs,
        rollout_freq,
        num_videos,
        num_sequences,
        max_steps,
        num_procs,
        n_eval,
        use_mp,
        task_embedding_format,
        empty_cache,
        debug,
        device,
        render_size: int = 224,
        eval_seed: Optional[int] = None,
    ):
        self.device = device
        self.eval_seed = eval_seed
        self.task_order = 0
        self.bddl_folder = get_libero_path("bddl_files")
        self.init_states_folder = get_libero_path("init_states")
        self.task_embedding_format =task_embedding_format
        self.benchmark_name = benchmark_name
        self.benchmark_dict = benchmark.get_benchmark_dict()
        self.benchmark_instance = self.benchmark_dict[self.benchmark_name]()
        self.num_tasks = self.benchmark_instance.get_num_tasks()
        self.task_names = self.benchmark_instance.get_task_names()
        self.benchmark = get_benchmark(self.benchmark_name)(self.task_order)
        self.n_eval = n_eval
        self.env_cfg = env_cfg
        self.img_h = int(render_size)
        self.img_w = int(render_size)
        self.rank = None
        self.world_size = None
        self.skip_epochs = skip_epochs
        self.rollout_freq = rollout_freq
        self.num_videos = num_videos
        self.num_sequences = num_sequences
        self.max_steps = max_steps
        self.num_procs = num_procs
        self.use_mp = use_mp
        self.empty_cache = empty_cache
        self.debug = debug
        self.device = None
        self.eval_sequences = None
        self.init_states_paths = []
        self.cfg = {}
        self.descriptions = []
        self.create_cfg_for_libero(self.task_embedding_format)
        for i in range(self.num_tasks):

            task_i = self.benchmark_instance.get_task(0)

            self.init_states_paths.append(
                os.path.join(self.init_states_folder, self.task_names[i], task_i.init_states_file)
            )
            self.descriptions.append(self.benchmark_instance.get_task(i).language)
            task_embs = get_task_embs(self.cfg, self.descriptions)
            self.benchmark_instance.set_task_embs(task_embs)

        self.all_tasks = list(range(self.benchmark_instance.n_tasks))

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Called when the validation loop begins."""
        if self.benchmark is None:
            self.device = pl_module.device

            if dist.is_available() and dist.is_initialized():
                self.eval_sequences = sequences_for_rank(self.num_sequences)
            else:
                self.eval_sequences = get_sequences(self.num_sequences)

            self.benchmark = get_benchmark(self.benchmark_name)(self.eval_sequences)

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule, *args) -> None:

        rank = dist.get_rank() if dist.is_initialized() else 0
        self.device = pl_module.device
        transforms = trainer.datamodule.transforms['val']
        self.transforms = hydra.utils.instantiate(transforms)

        if pl_module.current_epoch == 0 and self.skip_epochs > 0:
            pl_module.log("eval_lh/avg_seq_len", torch.tensor(0.0), on_step=False, sync_dist=True)
        elif pl_module.current_epoch == self.skip_epochs or ((pl_module.current_epoch - self.skip_epochs) >= 0 and (pl_module.current_epoch - self.skip_epochs) % self.rollout_freq == 0):
            successes = self.evaluate_policy(pl_module)

            successes = gather_results(successes)
            result_array = sum(successes) / len(successes)

            log_rank_0(f"eval_lh/avg_seq_len success rate {torch.tensor(result_array)}")
            pl_module.log("eval_lh/avg_seq_len", torch.tensor(result_array), on_epoch=True, sync_dist=True)

            for success, task_name in zip(successes, self.task_names):
                log_rank_0(f"eval_lh/sr_{task_name} with success {success}")
                pl_module.log(f"eval_lh/sr_{task_name}", success, on_step=False, sync_dist=True)
            print('done')
            print()

    def evaluate_policy(self, model, store_video=False):
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        successes = []

        if self.device is None:
            self.device = model.device
        model.eval()
        if hasattr(model, "clear_eval_cache"):
            model.clear_eval_cache()
        if self.use_mp:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"

        try:
            for idx in self.all_tasks:
                task_name = self.task_names[idx]
                task_i = self.benchmark_instance.get_task(idx)
                task_emb = self.benchmark_instance.task_embs[idx]
                task_str = f"k{self.all_tasks[-1]}_p{idx}"
                log_rank_0(f"GPU {rank} starting to evaluate: {task_name}")
                success_rate = self.evaluate_task_parallel(
                    model, task_i, task_emb, task_str, idx, world_size, rank, store_video=store_video
                )
                successes.append(success_rate)
        finally:
            if hasattr(model, "clear_eval_cache"):
                model.clear_eval_cache()

        return successes

    def _create_vector_env(self, env_args: Dict[str, Any], env_num: int):
        env_fns = [partial(_make_offscreen_env, env_args) for _ in range(env_num)]
        for attempt in range(5):
            try:
                if self.use_mp:
                    return _SpawnSubprocVectorEnv(env_fns)
                return DummyVectorEnv(env_fns)
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5)
        raise RuntimeError("Failed to create environment")

    def evaluate_task_parallel(self, model, task_i, task_emb, task_str, idx, world_size, rank, sim_states=None, store_video=False):
        # Determine the number of rollouts per GPU
        rollouts_per_gpu = self.n_eval // world_size
        extra_rollouts = self.n_eval % world_size
        start_rollout = rank * rollouts_per_gpu + min(rank, extra_rollouts)
        end_rollout = start_rollout + rollouts_per_gpu + (1 if rank < extra_rollouts else 0)
        eval_loop_num = end_rollout - start_rollout
        if eval_loop_num == 0:
            return 0.0

        env_args = {
            "bddl_file_name": os.path.join(
                self.bddl_folder, task_i.problem_folder, task_i.bddl_file
            ),
            "camera_heights": self.img_h,
            "camera_widths": self.img_w,
        }

        env_num = max(1, min(self.num_procs, eval_loop_num)) if self.use_mp else 1

        # Load fixed init states to keep evaluation deterministic across runs
        init_states_path = os.path.join(
            self.init_states_folder, task_i.problem_folder, task_i.init_states_file
        )
        init_states = torch.load(init_states_path, weights_only=False)

        multistep = max(1, int(getattr(model, "multistep", getattr(model, "act_window_size", 1))))
        action_dim = int(getattr(model, "action_dim", 7))
        proprio_history_len = max(1, int(getattr(model, "proprio_history_len", 1)))
        proprio_history_stride = max(1, int(getattr(model, "proprio_history_stride", 1)))
        proprio_buf_len = (proprio_history_len - 1) * proprio_history_stride + 1
        device = torch.device(self.device) if self.device is not None else model.device
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )

        num_success = 0
        env = None
        current_env_size = 0
        cv2_mod = None
        if store_video:
            import cv2 as cv2_mod

        try:
            with tqdm(total=eval_loop_num, desc="Evaluating") as pbar:
                for batch_start in range(start_rollout, end_rollout, env_num):
                    batch_n = min(env_num, end_rollout - batch_start)
                    if env is None or current_env_size != batch_n:
                        if env is not None:
                            env.close()
                        env = self._create_vector_env(env_args, batch_n)
                        current_env_size = batch_n

                    indices = np.arange(batch_start, batch_start + batch_n) % init_states.shape[0]
                    if self.eval_seed is not None:
                        episode_seeds = [
                            int(self.eval_seed) + idx * 1000 + int(ep_i)
                            for ep_i in indices
                        ]
                        env.seed(episode_seeds)
                    env.reset()
                    obs = env.set_init_state(init_states[indices])

                    # Dummy zero actions for initial physics settling
                    dummy = np.zeros((batch_n, action_dim))
                    for _ in range(5):
                        obs, _, _, _ = env.step(dummy)

                    if task_str != "" and sim_states is not None:
                        sim_state = env.get_sim_state()
                        for k in range(batch_n):
                            ep_i = batch_start + k
                            if ep_i < self.n_eval:
                                sim_states[ep_i].append(sim_state[k])

                    video_frames = [[] for _ in range(batch_n)] if store_video else None
                    dones = np.zeros(batch_n, dtype=bool)
                    action_chunks = np.zeros((batch_n, multistep, action_dim), dtype=np.float32)
                    proprio_buf = self._init_proprio_buffer(obs, batch_n, proprio_buf_len)

                    if self.eval_seed is not None:
                        batch_seed = int(self.eval_seed) + idx * 1000 + batch_start
                        random.seed(batch_seed)
                        np.random.seed(batch_seed)
                        torch.manual_seed(batch_seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(batch_seed)

                    with torch.inference_mode(), autocast_ctx:
                        for step in range(self.max_steps):
                            active_idx = np.where(~dones)[0]
                            if active_idx.size == 0:
                                break

                            chunk_pos = step % multistep
                            if chunk_pos == 0:
                                active_obs = [obs[k] for k in active_idx]
                                active_proprio = proprio_buf[active_idx, ::proprio_history_stride, :]
                                data, goal = self.process_env_obs_batch(
                                    active_obs,
                                    task_emb,
                                    task_i.language,
                                    proprio_obs_batch=active_proprio,
                                )
                                pred_chunks = model(data, goal)
                                action_chunks[active_idx] = (
                                    pred_chunks[:, :multistep].detach().float().cpu().numpy()
                                )

                            step_actions = action_chunks[active_idx, chunk_pos]
                            step_obs, _, step_done, _ = env.step(step_actions, id=active_idx)

                            for local_i, k in enumerate(active_idx):
                                obs[k] = step_obs[local_i]
                                if video_frames is not None:
                                    video_frames[k].append(obs[k]["agentview_image"])
                                if step_done[local_i]:
                                    dones[k] = True
                            self._update_proprio_buffer(proprio_buf, active_idx, step_obs)

                    if store_video and video_frames is not None:
                        for k in range(batch_n):
                            ep_i = batch_start + k
                            video_filename = f"rollout_{task_str}_{rank}_{ep_i}.mp4"
                            video_path = os.path.join(store_video, video_filename)
                            fourcc = cv2_mod.VideoWriter_fourcc(*"mp4v")
                            writer = cv2_mod.VideoWriter(video_path, fourcc, 20.0, (self.img_w, self.img_h))
                            for frame in video_frames[k]:
                                writer.write(frame)
                            writer.release()

                    num_success += int(dones.sum())
                    pbar.update(batch_n)
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    for w in getattr(env, "workers", []):
                        proc = getattr(w, "process", None)
                        if proc is not None and proc.is_alive():
                            proc.terminate()
            gc.collect()

        return num_success / eval_loop_num

    def create_cfg_for_libero(self, task_embedding_format):
        self.cfg = DictConfig({'task_embedding_format': task_embedding_format,
                               'data': {'max_word_len': 25}})

        self.cfg.policy = OmegaConf.create()
        self.cfg.policy.language_encoder = OmegaConf.create()
        self.cfg.policy.language_encoder.network_kwargs = OmegaConf.create()


    def translate_obs_space(self, obs_space):

        translated_dict = {}
        translated_dict['rgb_obs'] = {}
        translated_dict['rgb_obs']['rgb_static'] = obs_space['agentview_image']
        translated_dict["rgb_obs"]['rgb_gripper'] = obs_space['robot0_eye_in_hand_image']
        # Concatenate joint_pos (7D) + gripper_qpos (2D) = 9D to match training
        robot_obs = np.concatenate([
            obs_space['robot0_joint_pos'],
            obs_space['robot0_gripper_qpos']
        ], axis=-1)
        translated_dict['robot_obs'] = robot_obs
        translated_dict['gripper_states'] = obs_space['robot0_gripper_qpos']
        translated_dict['depth_obs'] = {}

        return translated_dict

    def apply_transforms(self, data, train=False):
        # Assuming data contains images in 'rgb_static' and 'rgb_gripper'
        for key in data['rgb_obs']:
            x = data['rgb_obs'][key]
            if len(x.shape) == 3:
                x = np.expand_dims(x, axis=0)
            x = torch.from_numpy(x).byte().permute(0, 3, 1, 2)
            for transform in self.transforms[key]:
                x = transform(x)
            data['rgb_obs'][key] = x.unsqueeze(0).to(self.device)
            # data['rgb_obs'][key] = transforms[key](data['rgb_obs'][key])

        # Convert robot_obs from numpy to tensor
        if 'robot_obs' in data and data['robot_obs'] is not None:
            robot_obs = data['robot_obs']
            if isinstance(robot_obs, np.ndarray):
                robot_obs = torch.from_numpy(robot_obs).float()
            if robot_obs.dim() == 1:
                robot_obs = robot_obs.unsqueeze(0)  # Add batch dim
            data['robot_obs'] = robot_obs.to(self.device)

        return data

    def process_env_obs(self, env_obs, lang_embed, lang_text=None):
        return_obs = self.translate_obs_space(env_obs)
        return_obs = self.apply_transforms(return_obs)

        goal = {}
        goal['lang_text'] = lang_text
        goal['lang'] = lang_embed

        return return_obs, goal

    @staticmethod
    def _extract_env_proprio(env_obs) -> np.ndarray:
        return np.concatenate(
            [env_obs["robot0_joint_pos"], env_obs["robot0_gripper_qpos"]],
            axis=-1,
        ).astype(np.float32, copy=False)

    @classmethod
    def _init_proprio_buffer(cls, obs_seq, batch_n: int, buf_len: int) -> np.ndarray:
        init_proprio = np.stack(
            [cls._extract_env_proprio(obs_seq[k]) for k in range(batch_n)],
            axis=0,
        )
        return np.repeat(init_proprio[:, None, :], buf_len, axis=1)

    @classmethod
    def _update_proprio_buffer(cls, proprio_buf: np.ndarray, active_idx: np.ndarray, step_obs) -> None:
        buf_len = proprio_buf.shape[1]
        for local_i, k in enumerate(active_idx):
            if buf_len > 1:
                proprio_buf[k, :-1] = proprio_buf[k, 1:]
            proprio_buf[k, -1] = cls._extract_env_proprio(step_obs[local_i])

    def process_env_obs_batch(self, env_obs_list, lang_embed, lang_text=None, proprio_obs_batch=None):
        """Translate and preprocess a batch of environment observations on device."""
        rgb_obs = {
            'rgb_static': np.stack([o['agentview_image'] for o in env_obs_list], axis=0),
            'rgb_gripper': np.stack([o['robot0_eye_in_hand_image'] for o in env_obs_list], axis=0),
        }
        for key, arr in rgb_obs.items():
            x = torch.from_numpy(arr).byte().permute(0, 3, 1, 2).to(self.device, non_blocking=True)
            for transform in self.transforms[key]:
                x = transform(x)
            rgb_obs[key] = x.unsqueeze(1)  # [B, 1, C, H, W]

        if proprio_obs_batch is not None:
            robot_obs = np.ascontiguousarray(proprio_obs_batch, dtype=np.float32)
        else:
            robot_obs = np.stack(
                [self._extract_env_proprio(o) for o in env_obs_list],
                axis=0,
            )
        gripper_states = np.stack([o['robot0_gripper_qpos'] for o in env_obs_list], axis=0)

        return_obs = {
            'rgb_obs': rgb_obs,
            'robot_obs': torch.from_numpy(robot_obs).float().to(self.device, non_blocking=True),
            'gripper_states': gripper_states,
            'depth_obs': {},
        }
        goal = {
            'lang_text': lang_text,
            'lang': lang_embed,
        }
        return return_obs, goal


class RolloutModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that only saves top-k checkpoints on epochs where RolloutLibero evaluated."""

    def _run_if_rollout_epoch(
        self, hook_name: str, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        rollout_cbs = [cb for cb in trainer.callbacks if isinstance(cb, RolloutLibero)]
        parent_hook = getattr(super(), hook_name)
        if rollout_cbs:
            rcb = rollout_cbs[0]
            ep = pl_module.current_epoch
            ran_rollout = ep == rcb.skip_epochs or (
                ep > rcb.skip_epochs and (ep - rcb.skip_epochs) % rcb.rollout_freq == 0
            )
            if not ran_rollout:
                return
            saved_freq = self._every_n_epochs
            self._every_n_epochs = 1
            try:
                parent_hook(trainer, pl_module)
            finally:
                self._every_n_epochs = saved_freq
            return
        parent_hook(trainer, pl_module)

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._run_if_rollout_epoch("on_validation_end", trainer, pl_module)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._run_if_rollout_epoch("on_train_epoch_end", trainer, pl_module)
