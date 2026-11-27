import pytest
import torch

from freezemarl.freeze_env import FrozenBalance, expected_frozen_fraction


def make_env(**kwargs):
    defaults = dict(num_envs=4, n_agents=4, seed=0)
    defaults.update(kwargs)
    return FrozenBalance(**defaults)


def test_expected_frozen_fraction_matches_feedback_numbers():
    assert expected_frozen_fraction(0.2, 20) == pytest.approx(0.8)
    assert expected_frozen_fraction(0.05, 20) == pytest.approx(0.5)


def test_freezes_last_k_steps_with_a_gap_between_them():
    env = make_env(num_envs=1)
    env.set_freeze_distribution(1.0, 1.0, (3,))  # a freeze starts whenever it can
    env.reset()
    pattern = []
    zero = torch.zeros(1, 4, 2)
    for _ in range(9):
        ob, _, done, _ = env.step(zero)
        if done.any():
            break
        pattern.append(int(ob.frozen.sum()))
    # frozen 3 steps, 1 free step, then the next freeze
    assert pattern[:8] == [1, 1, 1, 0, 1, 1, 1, 0][: len(pattern[:8])]
    assert max(pattern) == 1  # never more than one robot at a time


def test_reseed_gives_the_same_start_layouts():
    env = make_env(num_envs=3)
    starts = []
    for _ in range(2):
        env.reseed(7)
        env.reset()
        starts.append(torch.stack([env.scenario.package.state.pos, env.scenario.package.goal.state.pos]).clone())
        env.step(torch.rand(3, 4, 2))  # move things around before the next reset
    assert torch.allclose(starts[0], starts[1])
    env.reseed(8)
    env.reset()
    other = torch.stack([env.scenario.package.state.pos, env.scenario.package.goal.state.pos])
    assert not torch.allclose(starts[0], other)


def test_frozen_robot_ignores_its_action():
    actions_a = torch.zeros(2, 4, 2)
    actions_b = torch.zeros(2, 4, 2)
    actions_b[:, 0] = 1.0  # robot 0 tries to push hard in run B only
    positions = []
    for actions in (actions_a, actions_b):
        env = make_env(num_envs=2, seed=3)
        env.reset()
        env.remaining[:, 0] = 5  # robot 0 frozen in both envs
        env.freeze_k[:, 0] = 5
        env.step(actions)
        positions.append(env.agents[0].state.pos.clone())
    assert torch.allclose(positions[0], positions[1])


def test_unfrozen_robot_does_use_its_action():
    actions_b = torch.zeros(2, 4, 2)
    actions_b[:, 0] = 1.0
    positions = []
    for actions in (torch.zeros(2, 4, 2), actions_b):
        env = make_env(num_envs=2, seed=3)
        env.reset()
        env.step(actions)
        positions.append(env.agents[0].state.pos.clone())
    assert not torch.allclose(positions[0], positions[1])


def test_observation_shapes_and_teammate_list():
    env = make_env(teammate_obs=True, teammate_flag=True, prev_action_obs=True, critic_freeze_info=True)
    ob = env.reset()
    N, A = 4, 4
    assert ob.obs.shape == (N, A, env.base_obs_dim + 2)
    assert ob.team.shape == (N, A, A - 1, 5)
    assert ob.critic.shape == (N, env.critic_dim)
    env.remaining[:, 1] = 4
    ob = env._observe()
    # robot 0 sees one frozen teammate, robot 1 sees none
    assert torch.all(ob.team[:, 0, :, -1].sum(-1) == 1)
    assert torch.all(ob.team[:, 1, :, -1].sum(-1) == 0)
    assert torch.all(ob.teammate_frozen[:, 0]) and not ob.teammate_frozen[:, 1].any()


def test_teammate_relative_positions_are_correct():
    env = make_env(teammate_obs=True)
    ob = env.reset()
    pos = torch.stack([a.state.pos for a in env.agents], dim=1)
    # robot 0's teammates are robots 1, 2, 3 in some order
    expected = (pos[:, 1:] - pos[:, :1]).sort(dim=1).values
    got = ob.team[:, 0, :, :2].sort(dim=1).values
    assert torch.allclose(got, expected, atol=1e-6)


def test_success_bonus_only_changes_the_training_reward():
    rewards, returns = [], []
    for bonus in (0.0, 20.0):
        env = make_env(num_envs=2, seed=5, success_bonus=bonus)
        env.reset()
        # package on goal in env 0 -> success
        env.scenario.package.set_pos(env.scenario.package.goal.state.pos[0], batch_index=0)
        _, reward, done, info = env.step(torch.zeros(2, 4, 2))
        assert bool(info["success"][0]) and not bool(info["success"][1])
        rewards.append(reward)
        returns.append(info["ep_return"])
    assert rewards[1][0] - rewards[0][0] == pytest.approx(20.0)
    assert rewards[1][1] == pytest.approx(float(rewards[0][1]))
    assert torch.allclose(returns[0], returns[1])  # logged task return is unchanged


def test_teammate_accel_shows_a_frozen_robot_only_falling():
    env = make_env(num_envs=2, n_agents=3, teammate_obs=True, teammate_accel=True, teammate_flag=True)
    ob = env.reset()
    assert ob.team.shape == (2, 3, 2, 7)  # rel pos, rel vel, accel, flag (last)
    assert torch.all(ob.team[..., 4:6] == 0)  # no acceleration on the first step
    push = torch.ones(2, 3, 2)
    env.step(push)
    env.remaining[:, 0] = 5  # robot 0 frozen for the next step
    env.freeze_k[:, 0] = 5
    ob, _, _, _ = env.step(push)
    accel_of_0 = ob.team[:, 1, 0, 4:6]  # robot 1's view of robot 0 (its first teammate)
    accel_of_2 = ob.team[:, 1, 1, 4:6]
    gravity = torch.tensor([0.0, -0.05])
    # frozen robot's accel should be close to just gravity
    assert (accel_of_0 - gravity).norm(dim=-1).max() < (accel_of_2 - gravity).norm(dim=-1).min()


def test_own_accel_and_previous_observation_inputs():
    env = make_env(num_envs=2, n_agents=3, prev_action_obs=True, own_accel=True, prev_obs=True)
    B = env.base_obs_dim
    assert env.obs_dim == B + 2 + 2 + B
    ob = env.reset()
    assert ob.obs.shape == (2, 3, env.obs_dim)
    assert torch.all(ob.obs[..., B + 2:B + 4] == 0)  # no acceleration on the first step
    assert torch.equal(ob.obs[..., B + 4:], ob.obs[..., :B])  # previous observation = current one at the start
    base_before = ob.obs[..., :B].clone()
    vel_before = torch.stack([a.state.vel for a in env.agents], dim=1).clone()
    ob, _, _, _ = env.step(torch.ones(2, 3, 2))
    vel_now = torch.stack([a.state.vel for a in env.agents], dim=1)
    assert torch.allclose(ob.obs[..., B + 2:B + 4], (vel_now - vel_before) / env.dt)
    assert torch.equal(ob.obs[..., B + 4:], base_before)


def test_time_input_counts_up_and_resets():
    env = make_env(num_envs=2, n_agents=3, max_steps=10, time_obs=True)
    assert env.obs_dim == env.base_obs_dim + 1 and env.critic_dim == 3 * env.base_obs_dim + 1
    ob = env.reset()
    assert torch.all(ob.obs[..., -1] == 0) and torch.all(ob.critic[:, -1] == 0)
    for t in range(3):
        ob, _, done, info = env.step(torch.zeros(2, 3, 2))
    assert torch.allclose(ob.obs[..., -1], torch.full((2, 3), 0.3))
    assert torch.allclose(info["terminal_critic"][:, -1], torch.full((2,), 0.3))
