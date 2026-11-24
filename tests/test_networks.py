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
