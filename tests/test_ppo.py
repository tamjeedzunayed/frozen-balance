import torch

from freezemarl.ppo import clipped_policy_loss, compute_gae


def test_gae_with_gamma_lambda_one_is_return_minus_value():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [0.5], [0.5]])
    zeros = torch.zeros(3, 1)
    adv, ret = compute_gae(rewards, values, zeros, zeros, torch.tensor([10.0]), gamma=1.0, lam=1.0)
    assert torch.allclose(ret[:, 0], torch.tensor([16.0, 15.0, 13.0]))
    assert torch.allclose(adv, ret - values)


def test_gae_stops_at_done_and_bootstraps_truncation():
    rewards = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    values = torch.zeros(2, 2)
    dones = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    # env 0 really ended at t=0, env 1 hit the time limit with V = 5
    bootstrap = torch.tensor([[0.0, 5.0], [0.0, 0.0]])
    adv, ret = compute_gae(rewards, values, dones, bootstrap, torch.tensor([100.0, 100.0]), gamma=1.0, lam=1.0)
    assert ret[0, 0] == 1.0  # nothing from the next episode leaks back
    assert ret[0, 1] == 6.0  # 1 + V(final obs)
    assert torch.allclose(ret[1], torch.tensor([101.0, 101.0]))


def test_zero_weight_samples_get_no_gradient():
    new_logp = torch.zeros(4, requires_grad=True)
    old_logp = torch.zeros(4)
    adv = torch.tensor([1.0, -1.0, 2.0, 3.0])
    weight = torch.tensor([1.0, 1.0, 0.0, 0.0])  # last two steps: robot was frozen
    clipped_policy_loss(new_logp, old_logp, adv, 0.2, weight).backward()
    assert torch.all(new_logp.grad[2:] == 0)
    assert torch.all(new_logp.grad[:2] != 0)


def test_value_norm_round_trip_and_scale():
    from freezemarl.train import ValueNorm

    vn = ValueNorm()
    x = torch.tensor([1.0, 2.0, 3.0])
    assert torch.allclose(vn.normalize(x), x)  # does nothing before the first update
    targets = torch.randn(1000) * 5 + 10
    vn.update(targets)
    z = vn.normalize(targets)
    assert abs(z.mean().item()) < 1e-3 and abs(z.std().item() - 1) < 0.01
    assert torch.allclose(vn.denormalize(z), targets, atol=1e-4)
