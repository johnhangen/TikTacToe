import random
import collections
import numpy as np
import torch


class ReplayBuffer:
    """Circular replay buffer storing transitions with phase information."""

    def __init__(self, capacity: int):
        self.buffer: collections.deque = collections.deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done, phase):
        self.buffer.append((
            np.array(obs, dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_obs, dtype=np.float32),
            bool(done),
            int(phase),
        ))

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        obs, action, reward, next_obs, done, phase = zip(*batch)
        return {
            "obs": torch.tensor(np.array(obs), dtype=torch.float32),
            "action": torch.tensor(action, dtype=torch.long),
            "reward": torch.tensor(reward, dtype=torch.float32),
            "next_obs": torch.tensor(np.array(next_obs), dtype=torch.float32),
            "done": torch.tensor(done, dtype=torch.float32),
            "phase": torch.tensor(phase, dtype=torch.long),
        }

    def __len__(self) -> int:
        return len(self.buffer)
