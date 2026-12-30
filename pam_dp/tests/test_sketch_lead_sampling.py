from types import SimpleNamespace

import pytest
import torch
from diffusers import DDIMScheduler

from diffusion_policy.policy.diffusion_transformer_bspline_sketch_image_policy import (
    DiffusionTransformerBSplineSketchImagePolicy as Policy,
)


class RecordingModel:
    def __init__(self):
        self.calls = []

    def __call__(self, sketch, action, timesteps, cond):
        self.calls.append((tuple(int(t) for t in timesteps), sketch.clone()))
        return sketch * 0.1, action * 0.1 + sketch.mean(dim=1, keepdim=True) * 0.02


class Sampler(SimpleNamespace):
    lead_steps = Policy.lead_steps


def sampler(lead_steps, num_inference_steps=16):
    # sketch_lead is a fraction of the budget; tests reason in steps.
    return Sampler(
        dtype=torch.float32, device=torch.device("cpu"),
        noise_scheduler=DDIMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2"),
        num_inference_steps=num_inference_steps,
        sketch_lead=lead_steps / num_inference_steps, independent_timesteps=True,
        model=RecordingModel(),
    )


@pytest.mark.parametrize("fraction,budget,expected", [
    (0.0, 16, 0), (1 / 16, 16, 1), (0.5, 16, 8), (1.0, 16, 16),
    (1 / 16, 8, 1), (1 / 16, 4, 0), (0.5, 4, 2), (0.5, 100, 50), (0.25, 100, 25),
    (1 / 16, 100, 6),
])
def test_lead_fraction_resolves_per_budget(fraction, budget, expected):
    policy = SimpleNamespace(sketch_lead=fraction)
    assert Policy.lead_steps(policy, budget) == expected


@pytest.mark.parametrize("lead", [0, 1, 2, 4, 8, 16])
def test_lead_schedule_and_finished_sketch(lead):
    policy = sampler(lead)
    sketch, action = Policy.conditional_sample(
        policy, (1, 3, 2), (1, 10, 2), None,
        generator=torch.Generator().manual_seed(42), eta=0,
    )
    calls = policy.model.calls
    assert len(calls) == 16 + lead
    ts = [int(t) for t in policy.noise_scheduler.timesteps]
    expected = [(ts[i], ts[0]) for i in range(lead)]
    expected += [(ts[min(i + lead, 15)], ts[i]) for i in range(16)]
    assert [call[0] for call in calls] == expected
    if lead:
        finished = calls[16][1]
        for _, value in calls[16:]:
            torch.testing.assert_close(value, finished, rtol=0, atol=0)
        torch.testing.assert_close(sketch, finished, rtol=0, atol=0)
    assert torch.isfinite(sketch).all() and torch.isfinite(action).all()


@pytest.mark.parametrize("budget", [4, 8, 16, 32, 100])
def test_same_fraction_gives_proportional_head_start_at_every_budget(budget):
    fraction = 0.25
    policy = Sampler(
        dtype=torch.float32, device=torch.device("cpu"),
        noise_scheduler=DDIMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2"),
        num_inference_steps=budget, sketch_lead=fraction, independent_timesteps=True,
        model=RecordingModel(),
    )
    Policy.conditional_sample(
        policy, (1, 3, 2), (1, 10, 2), None,
        generator=torch.Generator().manual_seed(0), eta=0,
    )
    lead = round(fraction * budget)
    assert len(policy.model.calls) == budget + lead
    # warm-up calls advance only the sketch clock while actions stay at t0
    ts = [int(t) for t in policy.noise_scheduler.timesteps]
    assert [c[0] for c in policy.model.calls[:lead]] == [(ts[i], ts[0]) for i in range(lead)]


def test_zero_lead_matches_original_synchronous_ddim():
    policy = sampler(0)
    generator = torch.Generator().manual_seed(42)
    sketch = torch.randn((1, 3, 2), generator=generator)
    action = torch.randn((1, 10, 2), generator=generator)
    policy.noise_scheduler.set_timesteps(16)
    for t in policy.noise_scheduler.timesteps:
        pred_s, pred_a = policy.model(sketch, action, (t, t), None)
        sketch = policy.noise_scheduler.step(pred_s, t, sketch, eta=0).prev_sample
        action = policy.noise_scheduler.step(pred_a, t, action, eta=0).prev_sample
    actual = Policy.conditional_sample(
        sampler(0), (1, 3, 2), (1, 10, 2), None,
        generator=torch.Generator().manual_seed(42), eta=0,
    )
    for result, expected in zip(actual, (sketch, action)):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("lead", [0, 4, 16])
def test_episode_generators_are_independent_of_batch_grouping(lead):
    seeds = [1001, 1002, 1003]
    batched = Policy.conditional_sample(
        sampler(lead), (3, 3, 2), (3, 10, 2), None,
        generator=[torch.Generator().manual_seed(s) for s in seeds], eta=0,
    )
    for index, seed in enumerate(seeds):
        single = Policy.conditional_sample(
            sampler(lead), (1, 3, 2), (1, 10, 2), None,
            generator=[torch.Generator().manual_seed(seed)], eta=0,
        )
        for batch, item in zip(batched, single):
            torch.testing.assert_close(batch[index:index + 1], item, rtol=0, atol=0)
