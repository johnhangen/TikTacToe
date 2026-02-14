import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from quantum_ttt.config import Config
from quantum_ttt.env import QuantumTTTEnv
from quantum_ttt.vector_env import VectorEnv
from quantum_ttt.model import DualHeadDQN, select_actions_batch
from quantum_ttt.replay_buffer import ReplayBuffer
from quantum_ttt.evaluate import run_evaluation, print_eval_results
from quantum_ttt.utils import RollingAverage


def compute_loss(
    policy_net: DualHeadDQN,
    target_net: DualHeadDQN,
    batch: dict[str, torch.Tensor],
    gamma: float,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    obs = batch["obs"]
    action = batch["action"]
    reward = batch["reward"]
    next_obs = batch["next_obs"]
    done = batch["done"]
    phase = batch["phase"]

    # Current Q-values from policy net
    measure_q, place_q = policy_net(obs)

    # Gather Q-value for the action taken, using phase to pick the right head
    measure_qa = measure_q.gather(1, action.clamp(max=1).unsqueeze(1)).squeeze(1)
    place_qa = place_q.gather(1, action.unsqueeze(1)).squeeze(1)
    current_q = torch.where(phase == 0, measure_qa, place_qa)

    # Double DQN with action masking on next-state Q-values
    with torch.no_grad():
        # Derive valid-action mask for place head from next_obs encoding.
        # Cell i is empty when the one-hot EMPTY bit (index i*5+0) is 1.
        empty_mask = torch.stack(
            [next_obs[:, i * 5] for i in range(9)], dim=1
        )  # (B, 9): 1.0 if cell empty, 0.0 otherwise
        place_invalid = (empty_mask < 0.5)  # True for occupied cells

        next_phase = next_obs[:, 45]  # phase bit from next observation

        # Policy net selects best action (Double DQN)
        p_measure_q, p_place_q = policy_net(next_obs)
        p_place_q_masked = p_place_q.clone()
        p_place_q_masked[place_invalid] = float("-inf")
        best_measure_a = p_measure_q.argmax(dim=1, keepdim=True)
        best_place_a = p_place_q_masked.argmax(dim=1, keepdim=True)

        # Target net evaluates the selected action
        t_measure_q, t_place_q = target_net(next_obs)
        next_measure_val = t_measure_q.gather(1, best_measure_a).squeeze(1)
        next_place_val = t_place_q.gather(1, best_place_a).squeeze(1)

        next_q = torch.where(next_phase < 0.5, next_measure_val, next_place_val)

        # After a place action (phase=1), current_player switches, so next_obs
        # is from the OPPONENT's perspective. In zero-sum games, opponent's
        # value = -our value, so we negate the bootstrap for place transitions.
        sign = torch.where(phase == 0, torch.ones_like(done), -torch.ones_like(done))
        target = reward + gamma * sign * next_q * (1.0 - done)

    td_errors = (current_q - target).detach().cpu().numpy()
    per_sample_loss = nn.functional.smooth_l1_loss(current_q, target, reduction="none")
    if weights is not None:
        per_sample_loss = per_sample_loss * weights
    loss = per_sample_loss.mean()
    return loss, td_errors


def train(
    config: Config | None = None,
    use_wandb: bool = False,
    resume_from: str | None = None,
):
    cfg = config or Config()
    num_envs = cfg.num_envs

    wandb = None
    if use_wandb:
        import wandb as _wandb
        wandb = _wandb
        if wandb.run is not None:
            # Already initialized (e.g. by sweep agent); just update config
            wandb.config.update({
                "per_alpha": cfg.per_alpha,
                "per_beta_start": cfg.per_beta_start,
                "per_beta_end": cfg.per_beta_end,
                "resumed_from": resume_from or "scratch",
            }, allow_val_change=True)
        else:
            wandb.init(
                project="quantum-ttt",
                config={
                    "obs_dim": cfg.obs_dim,
                    "hidden_size": cfg.hidden_size,
                    "num_hidden_layers": cfg.num_hidden_layers,
                    "lr": cfg.lr,
                    "gamma": cfg.gamma,
                    "epsilon_start": cfg.epsilon_start,
                    "epsilon_end": cfg.epsilon_end,
                    "epsilon_decay": cfg.epsilon_decay,
                    "buffer_size": cfg.buffer_size,
                    "batch_size": cfg.batch_size,
                    "target_sync_steps": cfg.target_sync_steps,
                    "tau": cfg.tau,
                    "grad_clip": cfg.grad_clip,
                    "num_episodes": cfg.num_episodes,
                    "num_envs": num_envs,
                    "per_alpha": cfg.per_alpha,
                    "per_beta_start": cfg.per_beta_start,
                    "per_beta_end": cfg.per_beta_end,
                    "eval_interval": cfg.eval_interval,
                    "eval_episodes": cfg.eval_episodes,
                    "resumed_from": resume_from or "scratch",
                },
            )

    venv = VectorEnv(num_envs, cfg)

    policy_net = DualHeadDQN(cfg)
    target_net = DualHeadDQN(cfg)

    if resume_from:
        checkpoint = torch.load(resume_from, weights_only=True)
        policy_net.load_state_dict(checkpoint)
        print(f"Resumed from {resume_from}")

    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_size, alpha=cfg.per_alpha)

    epsilon = cfg.epsilon_start
    total_steps = 0
    episode_count = 0

    win_tracker = RollingAverage(cfg.rolling_window)
    draw_tracker = RollingAverage(cfg.rolling_window)
    loss_tracker = RollingAverage(cfg.rolling_window)
    reward_tracker = RollingAverage(cfg.rolling_window)
    length_tracker = RollingAverage(cfg.rolling_window)

    # Per-env tracking
    last_transition = [[None, None] for _ in range(num_envs)]
    episode_rewards = np.zeros(num_envs, dtype=np.float64)
    episode_steps = np.zeros(num_envs, dtype=np.int32)

    obs_batch = venv.reset()
    last_log_episode = 0
    last_eval_episode = 0

    while episode_count < cfg.num_episodes:
        phases = venv.get_phases()
        valid_actions_batch = venv.get_valid_actions_batch()
        players = venv.get_current_players()

        actions = select_actions_batch(
            policy_net, obs_batch, phases, valid_actions_batch, epsilon
        )

        next_obs_batch, rewards, dones, infos, terminal_obs = venv.step(actions)

        for i in range(num_envs):
            if not infos[i].get("valid", True):
                continue

            # Use terminal obs for done envs, next_obs for ongoing
            next_obs_i = terminal_obs[i] if dones[i] else next_obs_batch[i]

            idx_before_push = buffer.pos
            buffer.push(
                obs_batch[i], actions[i], rewards[i],
                next_obs_i, dones[i], phases[i]
            )
            last_transition[i][players[i]] = idx_before_push

            # Mirror reward for opponent
            if dones[i] and rewards[i] != 0.0:
                opponent = 1 - players[i]
                opp_idx = last_transition[i][opponent]
                if opp_idx is not None:
                    old = buffer.data[opp_idx]
                    buffer.data[opp_idx] = (
                        old[0], old[1], -rewards[i], old[3], True, old[5]
                    )
                    # Boost priority so the updated transition gets sampled
                    buffer.tree.update(
                        opp_idx, buffer.max_priority ** buffer.alpha
                    )

            episode_rewards[i] += rewards[i]
            episode_steps[i] += 1

            if dones[i]:
                episode_count += 1

                # Track episode outcome
                env = venv.envs[i]
                # env was already reset, so check using reward
                if rewards[i] > 0:
                    win_tracker.add(1.0)
                    draw_tracker.add(0.0)
                elif rewards[i] < 0:
                    win_tracker.add(0.0)
                    draw_tracker.add(0.0)
                else:
                    win_tracker.add(0.0)
                    draw_tracker.add(1.0)

                reward_tracker.add(episode_rewards[i])
                length_tracker.add(episode_steps[i])

                # Reset per-env tracking
                episode_rewards[i] = 0.0
                episode_steps[i] = 0
                last_transition[i] = [None, None]

                # Epsilon decay per completed episode
                epsilon = max(cfg.epsilon_end, epsilon * cfg.epsilon_decay)

                if episode_count >= cfg.num_episodes:
                    break

        obs_batch = next_obs_batch
        total_steps += num_envs

        # Train
        if len(buffer) >= cfg.batch_size:
            beta = cfg.per_beta_start + (cfg.per_beta_end - cfg.per_beta_start) * min(1.0, episode_count / cfg.num_episodes)
            batch, per_indices, is_weights = buffer.sample(cfg.batch_size, beta=beta)
            loss, td_errors = compute_loss(policy_net, target_net, batch, cfg.gamma, weights=is_weights)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy_net.parameters(), cfg.grad_clip)
            optimizer.step()
            buffer.update_priorities(per_indices, td_errors)
            loss_tracker.add(loss.item())

            # Log Q-value stats
            if wandb and total_steps % 500 < num_envs:
                with torch.no_grad():
                    mq, pq = policy_net(batch["obs"])
                    wandb.log({
                        "q_values/measure_mean": mq.mean().item(),
                        "q_values/place_mean": pq.mean().item(),
                        "q_values/measure_max": mq.max().item(),
                        "q_values/place_max": pq.max().item(),
                    }, step=total_steps)

        # Soft update target net (Polyak averaging)
        if len(buffer) >= cfg.batch_size:
            for tp, pp in zip(target_net.parameters(), policy_net.parameters()):
                tp.data.copy_(cfg.tau * pp.data + (1.0 - cfg.tau) * tp.data)

        # Logging
        if episode_count >= last_log_episode + cfg.log_interval:
            last_log_episode = (episode_count // cfg.log_interval) * cfg.log_interval
            metrics = {
                "train/rolling_win_rate": win_tracker.mean,
                "train/rolling_draw_rate": draw_tracker.mean,
                "train/epsilon": epsilon,
                "train/rolling_loss": loss_tracker.mean,
                "train/rolling_reward": reward_tracker.mean,
                "train/rolling_episode_length": length_tracker.mean,
                "train/buffer_size": len(buffer),
                "train/total_steps": total_steps,
                "train/episode": episode_count,
            }
            print(
                f"Episode {episode_count:>6d} | "
                f"Win {win_tracker.mean:.3f} | "
                f"Draw {draw_tracker.mean:.3f} | "
                f"Eps {epsilon:.4f} | "
                f"Loss {loss_tracker.mean:.4f}"
            )
            if wandb:
                wandb.log(metrics, step=total_steps)

        # Periodic evaluation against random baseline
        if episode_count >= last_eval_episode + cfg.eval_interval:
            last_eval_episode = (episode_count // cfg.eval_interval) * cfg.eval_interval
            policy_net.eval()
            results = run_evaluation(
                policy_net, cfg, num_games=cfg.eval_episodes, record_samples=0
            )
            policy_net.train()

            print(
                f"  [Eval] Win {results['win_rate']:.1%} | "
                f"Loss {results['loss_rate']:.1%} | "
                f"Draw {results['draw_rate']:.1%}"
            )
            if wandb:
                wandb.log({
                    "eval/win_rate": results["win_rate"],
                    "eval/loss_rate": results["loss_rate"],
                    "eval/draw_rate": results["draw_rate"],
                    "eval/avg_episode_length": results["avg_episode_length"],
                    "eval/episode": episode_count,
                }, step=total_steps)

    # Save model
    torch.save(policy_net.state_dict(), "policy_net.pt")
    print("Model saved to policy_net.pt")

    # if wandb:
    #     wandb.save("policy_net.pt")
    #     wandb.finish()

    return policy_net
