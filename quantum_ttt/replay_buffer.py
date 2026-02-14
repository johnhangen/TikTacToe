import numpy as np
import torch


class SumTree:
    """Array-based binary tree for O(log n) proportional sampling."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)

    @property
    def total(self) -> float:
        return self.tree[0]

    def update(self, data_idx: int, priority: float):
        tree_idx = data_idx + self.capacity - 1
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx > 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += delta

    def retrieve(self, value: float) -> int:
        """Find the data index whose cumulative priority contains `value`."""
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        return idx - (self.capacity - 1)


class ReplayBuffer:
    """Circular replay buffer with Prioritized Experience Replay."""

    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.data: list = [None] * capacity
        self.tree = SumTree(capacity)
        self.pos = 0
        self.size = 0
        self.max_priority = 1.0
        self._eps = 1e-6

    def push(self, obs, action, reward, next_obs, done, phase):
        transition = (
            np.array(obs, dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_obs, dtype=np.float32),
            bool(done),
            int(phase),
        )
        self.data[self.pos] = transition
        self.tree.update(self.pos, self.max_priority ** self.alpha)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4) -> tuple:
        indices = np.empty(batch_size, dtype=np.int64)
        priorities = np.empty(batch_size, dtype=np.float64)
        segment = self.tree.total / batch_size

        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            value = np.random.uniform(lo, hi)
            idx = self.tree.retrieve(value)
            idx = np.clip(idx, 0, self.size - 1)
            indices[i] = idx
            priorities[i] = self.tree.tree[idx + self.tree.capacity - 1]

        probs = priorities / self.tree.total
        weights = (self.size * probs) ** (-beta)
        weights /= weights.max()

        batch = [self.data[idx] for idx in indices]
        obs, action, reward, next_obs, done, phase = zip(*batch)

        batch_dict = {
            "obs": torch.tensor(np.array(obs), dtype=torch.float32),
            "action": torch.tensor(action, dtype=torch.long),
            "reward": torch.tensor(reward, dtype=torch.float32),
            "next_obs": torch.tensor(np.array(next_obs), dtype=torch.float32),
            "done": torch.tensor(done, dtype=torch.float32),
            "phase": torch.tensor(phase, dtype=torch.long),
        }
        return batch_dict, indices, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, indices, td_errors):
        td_errors = np.abs(td_errors) + self._eps
        for idx, td in zip(indices, td_errors):
            priority = td ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, td)

    def __len__(self) -> int:
        return self.size
