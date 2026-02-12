import random
import torch
import numpy as np

from quantum_ttt.config import Config
from quantum_ttt.env import QuantumTTTEnv
from quantum_ttt.model import DualHeadDQN, select_action


def random_agent(valid_actions: list[int]) -> int:
    return random.choice(valid_actions)


def run_evaluation(
    policy_net: DualHeadDQN,
    config: Config,
    num_games: int | None = None,
    record_samples: int = 3,
) -> dict:
    """Run evaluation games against a random baseline.

    Returns dict with keys: win_rate, loss_rate, draw_rate, wins, losses, draws,
    total, sample_games.
    """
    cfg = config
    n = num_games or cfg.eval_episodes
    env = QuantumTTTEnv(cfg)

    wins, losses, draws = 0, 0, 0
    episode_lengths = []
    sample_games = []

    for game_idx in range(n):
        agent_is_red = (game_idx % 2 == 0)
        obs = env.reset()
        done = False
        record = game_idx < record_samples
        moves = []
        steps = 0

        while not done:
            player = env.current_player
            is_agent_turn = (player == 0) == agent_is_red
            phase = env.phase
            valid = env.get_valid_actions()

            if is_agent_turn:
                action = select_action(policy_net, obs, phase, valid, epsilon=0.0)
            else:
                action = random_agent(valid)

            if record:
                phase_name = "measure" if phase == 0 else "place"
                who = "Agent" if is_agent_turn else "Random"
                moves.append(f"  {who} ({phase_name}): action={action}")
                moves.append(env.render())

            obs, reward, done, info = env.step(action)
            if not info.get("valid", True):
                continue
            steps += 1

        episode_lengths.append(steps)

        winner = env._check_win()
        if winner is None:
            draws += 1
            outcome = "Draw"
        elif (winner == 3 and agent_is_red) or (winner == 4 and not agent_is_red):
            wins += 1
            outcome = "Agent Wins"
        else:
            losses += 1
            outcome = "Agent Loses"

        if record:
            moves.append(f"  Final board:")
            moves.append(env.render())
            moves.append(f"  Outcome: {outcome}")
            sample_games.append((game_idx, moves))

    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "total": n,
        "win_rate": wins / n,
        "loss_rate": losses / n,
        "draw_rate": draws / n,
        "avg_episode_length": sum(episode_lengths) / len(episode_lengths),
        "sample_games": sample_games,
    }


def print_eval_results(results: dict):
    total = results["total"]
    print(f"\nEvaluation over {total} games:")
    print(f"  Win rate:  {results['win_rate']:.1%} ({results['wins']}/{total})")
    print(f"  Loss rate: {results['loss_rate']:.1%} ({results['losses']}/{total})")
    print(f"  Draw rate: {results['draw_rate']:.1%} ({results['draws']}/{total})")

    for game_idx, moves in results["sample_games"]:
        print(f"\n--- Sample Game {game_idx + 1} ---")
        for line in moves:
            print(line)


def evaluate(model_path: str = "policy_net.pt", config: Config | None = None):
    cfg = config or Config()

    policy_net = DualHeadDQN(cfg)
    policy_net.load_state_dict(torch.load(model_path, weights_only=True))
    policy_net.eval()

    results = run_evaluation(policy_net, cfg)
    print_eval_results(results)
