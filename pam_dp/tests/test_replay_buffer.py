import numpy as np
import pytest
import zarr

from diffusion_policy.common.replay_buffer import ReplayBuffer


@pytest.mark.parametrize("factory", [ReplayBuffer.create_empty_numpy, ReplayBuffer.create_empty_zarr])
def test_replay_round_trip(factory, tmp_path):
    buffer = factory()
    for n in (100, 50):
        buffer.add_episode({"obs": np.full((n, 10), n), "action": np.ones((n, 2))})
    if buffer.backend == "zarr":
        buffer.set_chunks({"obs": (100, 10), "action": (100, 2)})
    path = str(tmp_path / "replay.zarr")
    buffer.save_to_store(zarr.DirectoryStore(path))
    restored = ReplayBuffer.copy_from_path(path, store=zarr.MemoryStore())
    np.testing.assert_array_equal(restored.pop_episode()["obs"], np.full((50, 10), 50))
    assert restored.n_episodes == 1
    np.testing.assert_array_equal(restored.get_episode(0)["obs"], np.full((100, 10), 100))
