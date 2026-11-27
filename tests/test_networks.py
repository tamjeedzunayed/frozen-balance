import torch

from freezemarl.networks import Actor, TeammateEncoder


def test_teammate_encoder_ignores_order():
    torch.manual_seed(0)
    enc = TeammateEncoder(teammate_dim=5, hidden=16)
    team = torch.randn(8, 3, 5)
    shuffled = team[:, torch.tensor([2, 0, 1])]
    assert torch.allclose(enc(team), enc(shuffled), atol=1e-6)


def test_recurrent_sequence_matches_step_by_step():
    torch.manual_seed(0)
    actor = Actor(obs_dim=6, act_dim=2, hidden=16, teammate_dim=4, recurrent=True, aux_head=True)
    T, B = 5, 3
    obs = torch.randn(T, B, 6)
    team = torch.randn(T, B, 2, 4)
    starts = torch.zeros(T, B)
    starts[0] = 1.0
    starts[3, 1] = 1.0  # env 1 starts a new episode at t=3, so its memory must reset
    h0 = torch.randn(B, 16)

    mean_seq, aux_seq = actor.sequence(obs, team, h0, starts)
    h = h0
    for t in range(T):
        dist, aux, h = actor.step(obs[t], team[t], h, starts[t])
        assert torch.allclose(dist.mean, mean_seq[t], atol=1e-5)
        assert torch.allclose(aux, aux_seq[t], atol=1e-5)


def test_pred_flag_never_sees_the_true_flag():
    from freezemarl.networks import Actor

    torch.manual_seed(0)
    actor = Actor(obs_dim=6, act_dim=2, hidden=16, teammate_dim=7, recurrent=True, aux_head=True, pred_flag=True)
    obs = torch.randn(5, 4, 6)
    team = torch.randn(5, 4, 2, 7)
    team_other_flag = team.clone()
    team[..., -1] = 0.0
    team_other_flag[..., -1] = 1.0  # only the true flag differs
    h0 = actor.initial_state(4, "cpu")
    starts = torch.zeros(5, 4)
    mean_a, _ = actor.sequence(obs, team, h0, starts)
    logits_a = actor.last_flag_logits.clone()
    mean_b, _ = actor.sequence(obs, team_other_flag, h0, starts)
    assert torch.equal(mean_a, mean_b)
    assert torch.equal(logits_a, actor.last_flag_logits)
    assert logits_a.shape == (5, 4, 2)  # one logit per teammate


def test_running_norm_matches_batch_statistics():
    from freezemarl.networks import RunningNorm

    torch.manual_seed(0)
    data = torch.randn(3000, 4) * torch.tensor([1.0, 2.0, 0.5, 3.0]) + torch.tensor([3.0, -1.0, 0.0, 10.0])
    norm = RunningNorm(4)
    for chunk in data.split(700):  # uneven chunks, as rollouts would give
        norm.update(chunk)
    assert torch.allclose(norm.mean, data.mean(0), atol=1e-4)
    assert torch.allclose(norm.var, data.var(0, unbiased=False), rtol=1e-3)
    out = norm(data)
    assert torch.allclose(out.mean(0), torch.zeros(4), atol=1e-3)
    assert torch.allclose(out.std(0, unbiased=False), torch.ones(4), atol=1e-3)


def test_tanh_normal_is_a_density_inside_the_range():
    from freezemarl.networks import TanhNormal

    for loc, std, scale in [(0.0, 0.6, 1.0), (1.5, 0.3, 1.0), (-0.7, 1.0, 2.0)]:
        d = TanhNormal(torch.tensor([loc], dtype=torch.float64), torch.tensor([std], dtype=torch.float64), scale)
        a = torch.linspace(-scale, scale, 200_001, dtype=torch.float64)[1:-1].unsqueeze(-1)
        total = (d.log_prob(a).exp().squeeze(-1) * (a[1, 0] - a[0, 0])).sum().item()
        assert abs(total - 1.0) < 1e-3, (loc, std, scale, total)
        s = TanhNormal(torch.full((5000, 1), loc), torch.full((5000, 1), std), scale).sample()
        assert s.abs().max().item() <= scale
        assert torch.isfinite(d.log_prob(torch.tensor([[scale]]))).all()  # an action right at the edge is still fine
