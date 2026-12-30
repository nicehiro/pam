from pathlib import Path

import numpy as np

from flower.datasets.utils.sketch_targets import (
    SketchTargetConfig,
    TargetNormalizer,
    arc_phase_targets,
    clamped_uniform_bspline_basis,
    clamped_uniform_bspline_knots,
    decode_bspline_coefficients,
    extract_sketch_target,
    fit_constrained_bspline,
    prepare_sketch_target_cache,
    sequence_target_at_index,
    uniform_time_targets,
)


class FakeSequenceDataset:
    def __init__(self, episodes):
        self.pad_frame_stack = True
        self.n_frame_stack = 1
        self.demos = list(episodes)
        self._episodes = episodes
        self._index_to_demo_id = {}
        self._demo_id_to_start_indices = {}
        self._demo_id_to_demo_length = {}
        index = 0
        for demo_id, episode in episodes.items():
            self._demo_id_to_start_indices[demo_id] = index
            self._demo_id_to_demo_length[demo_id] = len(episode["joint_states"])
            for _ in episode["joint_states"]:
                self._index_to_demo_id[index] = demo_id
                index += 1
        self.total_num_sequences = index

    def __len__(self):
        return self.total_num_sequences

    def get_dataset_for_ep(self, demo_id, key):
        return self._episodes[demo_id][key.split("/")[-1]]


def joint_path(values):
    values = np.asarray(values, dtype=np.float64)
    path = np.zeros((len(values), 7), dtype=np.float64)
    path[:, 0] = values
    path[:, 1] = np.sin(values)
    return path


def test_clamped_basis_is_partition_of_unity_with_exact_endpoints():
    phases = np.linspace(0.0, 1.0, 64)
    for num_control_points in (6, 12):
        basis = clamped_uniform_bspline_basis(num_control_points, 3, phases)
        np.testing.assert_allclose(basis.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_array_equal(basis[0], np.eye(num_control_points)[0])
        np.testing.assert_array_equal(basis[-1], np.eye(num_control_points)[-1])


def test_clamped_uniform_cubic_knot_vector():
    knots = clamped_uniform_bspline_knots(12, 3)

    assert knots.shape == (16,)
    np.testing.assert_array_equal(knots[:4], np.zeros(4))
    np.testing.assert_allclose(knots[4:-4], np.arange(1, 9) / 9)
    np.testing.assert_array_equal(knots[-4:], np.ones(4))


def test_constrained_spline_decodes_exact_anchor_and_terminal():
    path = joint_path(np.linspace(0.0, 2.0, 19))
    coefficients, basis, _ = fit_constrained_bspline(path, 12)
    decoded = decode_bspline_coefficients(coefficients[1:], basis)
    np.testing.assert_array_equal(coefficients[0], np.zeros(7, dtype=np.float32))
    np.testing.assert_allclose(decoded[0], 0.0, atol=0.0)
    np.testing.assert_allclose(decoded[-1], path[-1] - path[0], atol=1e-7)


def test_arc_targets_and_splines_ignore_duplicate_dwell_samples():
    original = joint_path([0.0, 0.5, 1.0, 1.5, 2.0])
    warped = original[[0, 0, 1, 2, 2, 2, 3, 4, 4]]

    np.testing.assert_allclose(arc_phase_targets(original, 11), arc_phase_targets(warped, 11))
    original_coefficients, _, _ = fit_constrained_bspline(original, 12)
    warped_coefficients, _, _ = fit_constrained_bspline(warped, 12)
    np.testing.assert_allclose(original_coefficients, warped_coefficients, atol=1e-6)

    time_targets = uniform_time_targets(warped, 11)
    assert np.all(np.isfinite(time_targets))
    assert not np.allclose(time_targets, uniform_time_targets(original, 11))


def test_zero_length_paths_are_finite_and_zero():
    path = np.repeat(joint_path([0.7]), 8, axis=0)
    for representation in ("arc_phase_points", "uniform_time_points", "bspline"):
        config = SketchTargetConfig(
            representation=representation,
            num_tokens=11,
            num_control_points=12,
        )
        target = extract_sketch_target(path, config)
        assert target.shape == config.target_shape
        assert np.all(np.isfinite(target))
        np.testing.assert_array_equal(target, np.zeros_like(target))


def test_sketch_target_shapes():
    joints = joint_path(np.arange(10, dtype=np.float64))
    configs = {
        "s6": SketchTargetConfig(representation="bspline", num_control_points=6),
        "s12": SketchTargetConfig(representation="bspline", num_control_points=12),
        "p11": SketchTargetConfig(representation="arc_phase_points", num_tokens=11),
        "f11": SketchTargetConfig(representation="uniform_time_points", num_tokens=11),
    }
    expected_shapes = {
        "s6": (5, 7),
        "s12": (11, 7),
        "p11": (11, 7),
        "f11": (11, 7),
    }
    for name, config in configs.items():
        assert extract_sketch_target(joints, config).shape == expected_shapes[name]


def test_sequence_anchor_is_last_consumed_observation_and_never_crosses_demos():
    episodes = {
        "demo_0": {
            "joint_states": joint_path([0, 1, 2, 3]),
            "gripper_states": np.zeros((4, 2)),
        },
        "demo_1": {
            "joint_states": joint_path([100, 101, 102]),
            "gripper_states": np.zeros((3, 2)),
        },
    }
    dataset = FakeSequenceDataset(episodes)
    config = SketchTargetConfig(
        representation="arc_phase_points",
        num_tokens=1,
        anchor_offset=1,
    )

    first = sequence_target_at_index(dataset, 0, config)
    end_of_first = sequence_target_at_index(dataset, 3, config)
    start_of_second = sequence_target_at_index(dataset, 4, config)
    np.testing.assert_allclose(first[0], episodes["demo_0"]["joint_states"][-1] - episodes["demo_0"]["joint_states"][1])
    np.testing.assert_array_equal(end_of_first, np.zeros((1, 7), dtype=np.float32))
    np.testing.assert_allclose(start_of_second[0], episodes["demo_1"]["joint_states"][-1] - episodes["demo_1"]["joint_states"][1])
    assert abs(start_of_second[0, 0]) < 10


def test_normalization_round_trip_and_constant_dimensions():
    minimum = np.array([[-2.0, 4.0], [1.0, -3.0]])
    maximum = np.array([[2.0, 4.0], [5.0, 7.0]])
    values = np.array([[[-2.0, 4.0], [5.0, 2.0]], [[2.0, 4.0], [1.0, 7.0]]])
    normalizer = TargetNormalizer(minimum, maximum)
    normalized = normalizer.normalize(values)
    assert normalized.min() >= -1.0
    assert normalized.max() <= 1.0
    np.testing.assert_allclose(normalizer.denormalize(normalized), values, atol=1e-6)


def test_cache_is_global_normalized_reusable_and_keyed_by_settings(tmp_path: Path):
    episodes_a = {
        "demo_0": {
            "joint_states": joint_path([0, 1, 2, 3]),
            "gripper_states": np.zeros((4, 2)),
        }
    }
    episodes_b = {
        "demo_0": {
            "joint_states": joint_path([-2, -1, 1, 4]),
            "gripper_states": np.zeros((4, 2)),
        }
    }
    datasets = [FakeSequenceDataset(episodes_a), FakeSequenceDataset(episodes_b)]
    source_paths = [tmp_path / "a.hdf5", tmp_path / "b.hdf5"]
    for path in source_paths:
        path.write_bytes(b"dataset identity")
    config = SketchTargetConfig(representation="arc_phase_points", num_tokens=3)

    prepared = prepare_sketch_target_cache(datasets, source_paths, config, tmp_path / "cache")
    reused = prepare_sketch_target_cache(datasets, source_paths, config, tmp_path / "cache")
    assert prepared.cache_dir == reused.cache_dir
    assert (prepared.cache_dir / "manifest.json").is_file()
    assert prepared.target_min.shape == (3, 7)
    for path in prepared.target_paths:
        normalized = np.load(path, mmap_mode="r")
        assert normalized.min() >= -1.0
        assert normalized.max() <= 1.0

    raw = sequence_target_at_index(datasets[0], 0, config)
    normalized = np.load(prepared.target_paths[0], mmap_mode="r")[0]
    restored = TargetNormalizer(prepared.target_min, prepared.target_max).denormalize(normalized)
    np.testing.assert_allclose(restored, raw, atol=1e-6)

    other_config = SketchTargetConfig(representation="arc_phase_points", num_tokens=4)
    other = prepare_sketch_target_cache(datasets, source_paths, other_config, tmp_path / "cache")
    assert other.cache_dir != prepared.cache_dir
