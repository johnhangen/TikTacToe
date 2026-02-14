import torch
import torch.nn as nn
import numpy as np
from quantum_ttt.config import Config


class DualHeadDQN(nn.Module):
    """DQN with shared trunk and two output heads (measure + place)."""

    def __init__(self, config: Config | None = None):
        super().__init__()
        cfg = config or Config()

        layers = []
        in_dim = cfg.obs_dim
        for _ in range(cfg.num_hidden_layers):
            layers.append(nn.Linear(in_dim, cfg.hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(cfg.dropout))
            in_dim = cfg.hidden_size
        self.trunk = nn.Sequential(*layers)

        self.measure_head = nn.Linear(cfg.hidden_size, 2)
        self.place_head = nn.Linear(cfg.hidden_size, 9)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (measure_q [B,2], place_q [B,9])."""
        features = self.trunk(obs)
        return self.measure_head(features), self.place_head(features)


def select_action(
    model: DualHeadDQN,
    obs: np.ndarray,
    phase: int,
    valid_actions: list[int],
    epsilon: float,
) -> int:
    """Epsilon-greedy action selection with action masking."""
    if np.random.random() < epsilon:
        return int(np.random.choice(valid_actions))

    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        measure_q, place_q = model(obs_t)

        if phase == 0:
            q = measure_q[0].clone()
            mask = torch.full_like(q, float("-inf"))
            for a in valid_actions:
                mask[a] = 0.0
            q = q + mask
        else:
            q = place_q[0].clone()
            mask = torch.full_like(q, float("-inf"))
            for a in valid_actions:
                mask[a] = 0.0
            q = q + mask

        return int(q.argmax().item())


def select_actions_batch(
    model: DualHeadDQN,
    obs_batch: np.ndarray,
    phases: np.ndarray,
    valid_actions_batch: list[list[int]],
    epsilon: float,
) -> np.ndarray:
    """Batched epsilon-greedy action selection with action masking.

    Args:
        obs_batch: (N, 46) observations
        phases: (N,) phase per env
        valid_actions_batch: list of N lists of valid actions
        epsilon: exploration rate

    Returns:
        (N,) array of selected actions
    """
    n = len(obs_batch)
    actions = np.zeros(n, dtype=np.int64)

    # Determine which envs explore vs exploit
    explore_mask = np.random.random(n) < epsilon

    # Random actions for exploring envs
    for i in np.where(explore_mask)[0]:
        actions[i] = np.random.choice(valid_actions_batch[i])

    # Greedy actions for exploiting envs
    exploit_indices = np.where(~explore_mask)[0]
    if len(exploit_indices) > 0:
        with torch.no_grad():
            obs_t = torch.tensor(obs_batch[exploit_indices], dtype=torch.float32)
            measure_q, place_q = model(obs_t)

            for idx, env_i in enumerate(exploit_indices):
                if phases[env_i] == 0:
                    q = measure_q[idx].clone()
                else:
                    q = place_q[idx].clone()

                mask = torch.full_like(q, float("-inf"))
                for a in valid_actions_batch[env_i]:
                    mask[a] = 0.0
                q = q + mask
                actions[env_i] = int(q.argmax().item())

    return actions
