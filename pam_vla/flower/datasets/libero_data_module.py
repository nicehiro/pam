import os
import torch
from torch.utils.data import DataLoader, ConcatDataset, Dataset
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
import hydra
import random
import numpy as np

from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark
from libero.lifelong.utils import get_task_embs

from flower.datasets.utils.libero_utils import get_dataset
from flower.datasets.utils.sketch_targets import (
    SketchTargetConfig,
    prepare_sketch_target_cache,
    sequence_target_at_index,
)

class TranslatedSequenceVLDataset(Dataset):
    def __init__(
        self,
        sequence_dataset,
        task_emb,
        task_description,
        obs_seq_len: int =1,
        act_seq_len: int =1,
        transforms=None,
        sketch_target_config=None,
        sketch_target_cache_path=None,
        proprio_history_len: int = 1,
        proprio_history_stride: int = 1,
        action_offset: int = 0,
    ):
        if proprio_history_len < 1:
            raise ValueError("proprio_history_len must be >= 1")
        if proprio_history_stride < 1:
            raise ValueError("proprio_history_stride must be >= 1")
        if action_offset < 0:
            raise ValueError("action_offset must be >= 0")
        self.obs_seq_len = obs_seq_len
        self.act_seq_len = act_seq_len
        self.proprio_history_len = int(proprio_history_len)
        self.proprio_history_stride = int(proprio_history_stride)
        self.action_offset = int(action_offset)
        self.transforms = hydra.utils.instantiate(transforms)
        self.sequence_dataset = sequence_dataset
        # add goal mode to the sequence dataset
        self.sequence_dataset.goal_mode = "last"
        self.task_emb = task_emb
        self.task_description = task_description
        self.n_demos = self.sequence_dataset.n_demos
        self.total_num_sequences = self.sequence_dataset.total_num_sequences
        self.sketch_target_config = sketch_target_config
        self.sketch_target_cache_path = sketch_target_cache_path
        self._sketch_target_cache = None

    def __len__(self):
        return len(self.sequence_dataset)

    def _extract_sketch_targets(self, idx):
        if self.sketch_target_cache_path is not None:
            if self._sketch_target_cache is None:
                self._sketch_target_cache = np.load(
                    self.sketch_target_cache_path,
                    mmap_mode="r",
                )
            return np.array(self._sketch_target_cache[idx], dtype=np.float32, copy=True)
        return sequence_target_at_index(self.sequence_dataset, idx, self.sketch_target_config)

    def _extract_proprio_history(self, idx: int) -> np.ndarray:
        demo_id = self.sequence_dataset._index_to_demo_id[idx]
        demo_start = self.sequence_dataset._demo_id_to_start_indices[demo_id]
        demo_length = self.sequence_dataset._demo_id_to_demo_length[demo_id]
        frame_offset = 0 if self.sequence_dataset.pad_frame_stack else self.sequence_dataset.n_frame_stack - 1
        anchor_offset = max(self.obs_seq_len - 1, 0)
        anchor = min(idx - demo_start + frame_offset + anchor_offset, demo_length - 1)

        stride = self.proprio_history_stride
        history_len = self.proprio_history_len
        span = (history_len - 1) * stride
        start = max(0, anchor - span)

        joint_slice = np.asarray(
            self.sequence_dataset.get_dataset_for_ep(demo_id, "obs/joint_states")[start : anchor + 1],
            dtype=np.float32,
        )
        gripper_slice = np.asarray(
            self.sequence_dataset.get_dataset_for_ep(demo_id, "obs/gripper_states")[start : anchor + 1],
            dtype=np.float32,
        )
        state_slice = np.concatenate([joint_slice, gripper_slice], axis=-1)
        rel_indices = np.clip(
            anchor - np.arange(history_len - 1, -1, -1) * stride - start,
            0,
            state_slice.shape[0] - 1,
        )
        return state_slice[rel_indices]

    def _extract_actions_with_offset(self, idx: int) -> np.ndarray:
        demo_id = self.sequence_dataset._index_to_demo_id[idx]
        demo_start = self.sequence_dataset._demo_id_to_start_indices[demo_id]
        demo_length = self.sequence_dataset._demo_id_to_demo_length[demo_id]
        frame_offset = 0 if self.sequence_dataset.pad_frame_stack else self.sequence_dataset.n_frame_stack - 1
        anchor_offset = max(self.obs_seq_len - 1, 0)
        start = idx - demo_start + frame_offset + anchor_offset + self.action_offset
        ep_actions = np.asarray(
            self.sequence_dataset.get_dataset_for_ep(demo_id, "actions"),
            dtype=np.float32,
        )
        indices = np.clip(
            np.arange(start, start + self.act_seq_len),
            0,
            demo_length - 1,
        )
        return np.array(ep_actions[indices], dtype=np.float32, copy=True)

    def __getitem__(self, idx):
        main_dict = {}
        return_dict = self.sequence_dataset.__getitem__(idx)
        return_dict["task_emb"] = self.task_emb
        return_dict["lang_text"] = self.task_description
        return_dict = self.get_des_act_obs_sequence(return_dict)
        main_dict["lang"] = self.translation_dict(return_dict)

        if self.proprio_history_len > 1:
            main_dict["lang"]["robot_obs"] = self._extract_proprio_history(idx)
        if self.action_offset > 0:
            main_dict["lang"]["actions"] = self._extract_actions_with_offset(idx)

        # Extract sketch targets if configured
        if self.sketch_target_config is not None:
            main_dict["lang"]["sketch_targets"] = self._extract_sketch_targets(idx)

        # Apply transforms
        if self.transforms:
            main_dict = self.apply_transforms(main_dict["lang"])
        main_dict['idx'] = idx
        return main_dict

    def apply_transforms(self, data, train=True):
        # Assuming data contains images in 'rgb_static' and 'rgb_gripper'
        if train:
            transforms = self.transforms['train']
        for key in data['rgb_obs']:
            x = data['rgb_obs'][key]
            x = torch.from_numpy(x).byte().permute(0, 3, 1, 2)
            for transform in transforms[key]:
                x = transform(x)
            data['rgb_obs'][key] = x
            # data['rgb_obs'][key] = transforms[key](data['rgb_obs'][key])

        return data

    def get_des_act_obs_sequence(self, return_dict):

        for key in return_dict['obs']:
            return_dict['obs'][key] = return_dict['obs'][key][:self.obs_seq_len]
        return_dict['actions'] = return_dict['actions'][:self.act_seq_len]

        return_dict['robot_obs'] = return_dict['obs']['joint_states'][:self.obs_seq_len]
        return_dict['gripper_states'] = return_dict['obs']['gripper_states'][:self.obs_seq_len]

        return return_dict

    def translation_dict(self, dict):
        translated_dict = {}
        # dict['obs'] = self.combine_goal_obs_with_obs(dict['obs'], dict['goal_obs'])
        if 'obs' in dict.keys():
            translated_dict['rgb_obs'] = {}
            translated_dict["rgb_obs"]['rgb_static'] = dict['obs']['agentview_rgb']
            translated_dict["rgb_obs"]['rgb_gripper'] = dict['obs']['eye_in_hand_rgb']
            translated_dict['robot_obs'] = dict['obs']['joint_states']
            # translated_dict['gripper_states'] = dict['obs']['gripper_states']

        translated_dict['lang_text'] = dict['lang_text']
        translated_dict['depth_obs'] = {}
        translated_dict['actions'] = dict['actions']
        # Concatenate joint_states and gripper_states for all history frames
        # dict['robot_obs'] shape: [obs_seq_len, 7] (joint_states)
        # dict['gripper_states'] shape: [obs_seq_len, 2] (gripper)
        translated_dict['robot_obs'] = np.concatenate([dict['robot_obs'], dict['gripper_states']], axis=-1)
        return translated_dict

    def combine_goal_obs_with_obs(self, obs, goal_obs):
        combined_obs = {}
        for key in obs:
            if key in ('actions'):
                combined_obs[key] = obs[key]
            else:
                combined_obs[key] = np.concatenate([obs[key], np.expand_dims(goal_obs[key], axis=0)],axis=0)
        return combined_obs


class LiberoDataModule(pl.LightningDataModule):

    def __init__(
        self,
        datasets: DictConfig,
        observation_space:  DictConfig,
        num_workers: int = 8,
        transforms: DictConfig = None,  # Replace with your default transforms
        shuffle_val: bool = False,
        benchmark_name: str = 'libero_goal',
        task_embedding_format: str = 'clip',
        split_ratio: float = 0.0,
        use_sketches: bool = True,
        sketch_representation: str = "bspline",
        sketch_num_tokens: int = 11,
        sketch_num_control_points: int = 12,
        sketch_spline_degree: int = 3,
        sketch_spline_samples: int = 64,
        sketch_cache_dir: str = None,
        proprio_history_len: int = 1,
        proprio_history_stride: int = 1,
        action_offset: int = 0,
        **kwargs,
    ):
        super().__init__()
        if proprio_history_len < 1:
            raise ValueError("proprio_history_len must be >= 1")
        if proprio_history_stride < 1:
            raise ValueError("proprio_history_stride must be >= 1")
        if action_offset < 0:
            raise ValueError("action_offset must be >= 0")
        self.datasets_cfg = datasets
        self.num_workers = num_workers
        self.transforms = transforms
        self.shuffle_val = shuffle_val
        self.train_datasets = []
        self.val_datasets = []
        self.train_sampler = None
        self.val_sampler = None
        self.modalities = []
        self.benchmark_name = benchmark_name
        self.task_embedding_format = task_embedding_format
        self.split_ratio = split_ratio
        self.use_sketches = use_sketches
        self.sketch_representation = sketch_representation
        self.sketch_num_tokens = sketch_num_tokens
        self.sketch_num_control_points = sketch_num_control_points
        self.sketch_spline_degree = sketch_spline_degree
        self.sketch_spline_samples = sketch_spline_samples
        self.sketch_cache_dir = sketch_cache_dir
        self.proprio_history_len = int(proprio_history_len)
        self.proprio_history_stride = int(proprio_history_stride)
        self.action_offset = int(action_offset)
        self.sketch_diagnostics = None

    def create_cfg_for_libero(self, task_embedding_format):
        self.cfg = DictConfig({'task_embedding_format': task_embedding_format,
                               'data': {'max_word_len': 25}})

        self.cfg.policy = OmegaConf.create()
        self.cfg.policy.language_encoder = OmegaConf.create()
        self.cfg.policy.language_encoder.network_kwargs = OmegaConf.create()

    def translate_obs_space(self, obs_space):
        self.libero_observation_space = {}
        self.libero_observation_space['rgb'] = obs_space['rgb_obs']

        # self.libero_observation_space['modality']['depth'] = []
        self.libero_observation_space['low_dim'] = obs_space['state_obs']

    def _initialize_datasets(self, datasets_cfg):
        self.translate_obs_space(datasets_cfg.lang_dataset.obs_space)

        benchmark_name = self.benchmark_name
        benchmark_instance = get_benchmark(benchmark_name)()
        num_tasks = benchmark_instance.get_num_tasks()
        datasets_default_path = datasets_cfg.get('custom_data_path', get_libero_path("datasets"))

        dataset_entries = []
        descriptions = []

        for i in range(num_tasks):
            dataset_path = os.path.join(datasets_default_path, benchmark_instance.get_task_demonstration(i))

            task_i_dataset, shape_meta = get_dataset(
                dataset_path=dataset_path,
                obs_modality=self.libero_observation_space,
                initialize_obs_utils=(i == 0),
                seq_len=datasets_cfg.lang_dataset.action_seq_len,
            )
            descriptions.append(benchmark_instance.get_task(i).language)
            dataset_entries.append((task_i_dataset, descriptions[i], dataset_path))

        task_embs = get_task_embs(self.cfg, descriptions)
        benchmark_instance.set_task_embs(task_embs)

        target_config = None
        target_paths = [None] * len(dataset_entries)
        if self.use_sketches:
            target_config = SketchTargetConfig(
                representation=self.sketch_representation,
                num_tokens=self.sketch_num_tokens,
                num_control_points=self.sketch_num_control_points,
                spline_degree=self.sketch_spline_degree,
                spline_samples=self.sketch_spline_samples,
                anchor_offset=max(int(datasets_cfg.lang_dataset.obs_seq_len) - 1, 0),
            )
            prepared_cache = prepare_sketch_target_cache(
                [entry[0] for entry in dataset_entries],
                [entry[2] for entry in dataset_entries],
                target_config,
                self.sketch_cache_dir,
            )
            target_paths = list(prepared_cache.target_paths)
            self.sketch_diagnostics = prepared_cache.diagnostics

        train_datasets = [
            TranslatedSequenceVLDataset(
                sequence_dataset,
                task_embs[task_index],
                description,
                act_seq_len=datasets_cfg.lang_dataset.action_seq_len,
                obs_seq_len=datasets_cfg.lang_dataset.obs_seq_len,
                transforms=self.transforms,
                sketch_target_config=target_config,
                sketch_target_cache_path=target_path,
                proprio_history_len=self.proprio_history_len,
                proprio_history_stride=self.proprio_history_stride,
                action_offset=self.action_offset,
            )
            for task_index, ((sequence_dataset, description, _), target_path) in enumerate(
                zip(dataset_entries, target_paths)
            )
        ]

        concat_train_datasets = ConcatDataset(train_datasets)

        val_datasets = {
            'lang': concat_train_datasets,
        }

        datasets = {
            'lang': concat_train_datasets,
        }

        return datasets, val_datasets

    def setup(self, stage=None):
        self.create_cfg_for_libero(self.task_embedding_format)
        self.train_datasets, self.val_datasets = self._initialize_datasets(self.datasets_cfg)
        self.modalities.append('lang')


    def train_dataloader(self):
        return {
            key: DataLoader(
                dataset,
                batch_size=self.datasets_cfg.lang_dataset.batch_size,
                num_workers=self.num_workers,
                pin_memory=True,
                shuffle=True,
            )
            for key, dataset in self.train_datasets.items()
        }

    def val_dataloader(self):
        val_dataloaders = {
            key: DataLoader(
                dataset,
                batch_size=self.datasets_cfg.lang_dataset.batch_size,
                num_workers=self.num_workers,
                shuffle=False,
                pin_memory=True,
            ) for key, dataset in self.val_datasets.items()
        }
        return list(val_dataloaders.values())


def split_trajectories(num_trajectories, train_ratio=0.8):
    num_train = int(num_trajectories * train_ratio)
    trajectory_indices = list(range(num_trajectories))
    random.shuffle(trajectory_indices)

    train_indices = trajectory_indices[:num_train]
    val_indices = trajectory_indices[num_train:]

    return train_indices, val_indices
