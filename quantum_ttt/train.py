import torch
import torch.nn as nn
import torch.optim as optim

from quantum_ttt.config import Config
from quantum_ttt.env import QuantumTTTEnv
from quantum_ttt.model import DualHeadDQN, select_action
from quantum_ttt.replay_buffer import ReplayBuffer
from quantum_ttt.evaluate import run_evaluation, print_eval_results
from quantum_ttt.utils import RollingAverage


def compute_loss(
    policy_net: DualHeadDQN,
    target_net: DualHeadDQN,
    batch: dict[str, torch.Tensor],
    gamma: float,
) -> torch.Tensor:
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

    # Next-state Q-values from target net
    with torch.no_grad():
        next_measure_q, next_place_q = target_net(next_obs)
        next_phase = next_obs[:, 45]  # phase bit from next observation
        next_max_measure = next_measure_q.max(dim=1).values
        next_max_place = next_place_q.max(dim=1).values
        next_q = torch.where(next_phase < 0.5, next_max_measure, next_max_place)
        target = reward + gamma * next_q * (1.0 - done)

    loss = nn.functional.mse_loss(current_q, target)
    return loss


def train(
    config: Config | None = None,
    use_wandb: bool = False,
    resume_from: str | None = None,
):
    cfg = config or Config()

    wandb = None
    if use_wandb:
        import wandb as _wandb
        wandb = _wandb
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
                "num_episodes": cfg.num_episodes,
                "eval_interval": cfg.eval_interval,
                "eval_episodes": cfg.eval_episodes,
                "resumed_from": resume_from or "scratch",
            },
        )

    env = QuantumTTTEnv(cfg)

    policy_net = DualHeadDQN(cfg)
    target_net = DualHeadDQN(cfg)

    if resume_from:
        checkpoint = torch.load(resume_from, weights_only=True)
        policy_net.load_state_dict(checkpoint)
        print(f"Resumed from {resume_from}")

    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_size)

    epsilon = cfg.epsilon_start
    total_steps = 0

    win_tracker = RollingAverage(cfg.rolling_window)
    draw_tracker = RollingAverage(cfg.rolling_window)
    loss_tracker = RollingAverage(cfg.rolling_window)
    reward_tracker = RollingAverage(cfg.rolling_window)
    length_tracker = RollingAverage(cfg.rolling_window)

    for episode in range(1, cfg.num_episodes + 1):
        obs = env.reset()
        done = False
        last_transition = [None, None]
        episode_reward = 0.0
        episode_steps = 0

        while not done:
            player = env.current_player
            phase_before = env.phase
            valid = env.get_valid_actions()
            action = select_action(policy_net, obs, phase_before, valid, epsilon)
            next_obs, reward, done, info = env.step(action)

            if not info.get("valid", True):
                continue

            buffer.push(obs, action, reward, next_obs, done, phase_before)
            last_transition[player] = len(buffer) - 1

            if done and reward != 0.0:
                opponent = 1 - player
                if last_transition[opponent] is not None:
                    idx = last_transition[opponent]
                    old = buffer.buffer[idx]
                    buffer.buffer[idx] = (
                        old[0], old[1], -reward, old[3], True, old[5]
                    )

            episode_reward += reward
            obs = next_obs
            total_steps += 1
            episode_steps += 1

            # Train
            if len(buffer) >= cfg.batch_size:
                batch = buffer.sample(cfg.batch_size)
                loss = compute_loss(policy_net, target_net, batch, cfg.gamma)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_tracker.add(loss.item())

                # Log Q-value stats
                if wandb and total_steps % 500 == 0:
                    with torch.no_grad():
                        mq, pq = policy_net(batch["obs"])
                        wandb.log({
                            "q_values/measure_mean": mq.mean().item(),
                            "q_values/place_mean": pq.mean().item(),
                            "q_values/measure_max": mq.max().item(),
                            "q_values/place_max": pq.max().item(),
                        }, step=total_steps)

            # Sync target net
            if total_steps % cfg.target_sync_steps == 0:
                target_net.load_state_dict(policy_net.state_dict())

        # Track episode outcome
        winner = env._check_win()
        if winner == 3:
            win_tracker.add(1.0)
            draw_tracker.add(0.0)
        elif winner == 4:
            win_tracker.add(0.0)
            draw_tracker.add(0.0)
        else:
            win_tracker.add(0.0)
            draw_tracker.add(1.0)

        reward_tracker.add(episode_reward)
        length_tracker.add(episode_steps)

        # Epsilon decay
        epsilon = max(cfg.epsilon_end, epsilon * cfg.epsilon_decay)

        # Logging
        if episode % cfg.log_interval == 0:
            metrics = {
                "train/rolling_win_rate": win_tracker.mean,
                "train/rolling_draw_rate": draw_tracker.mean,
                "train/epsilon": epsilon,
                "train/rolling_loss": loss_tracker.mean,
                "train/rolling_reward": reward_tracker.mean,
                "train/rolling_episode_length": length_tracker.mean,
                "train/buffer_size": len(buffer),
                "train/total_steps": total_steps,
                "train/episode": episode,
            }
            print(
                f"Episode {episode:>6d} | "
                f"Win {win_tracker.mean:.3f} | "
                f"Draw {draw_tracker.mean:.3f} | "
                f"Eps {epsilon:.4f} | "
                f"Loss {loss_tracker.mean:.4f}"
            )
            if wandb:
                wandb.log(metrics, step=total_steps)

        # Periodic evaluation against random baseline
        if episode % cfg.eval_interval == 0:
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
                    "eval/episode": episode,
                }, step=total_steps)

    # Save model
    torch.save(policy_net.state_dict(), "policy_net.pt")
    print("Model saved to policy_net.pt")

    if wandb:
        wandb.save("policy_net.pt")
        wandb.finish()

    return policy_net
