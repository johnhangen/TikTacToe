import numpy as np
from quantum_ttt.config import Config
from quantum_ttt.env import QuantumTTTEnv


class VectorEnv:
    """Manages N independent QuantumTTTEnv instances for batched training."""

    def __init__(self, num_envs: int, config: Config | None = None):
        self.num_envs = num_envs
        self.cfg = config or Config()
        self.envs = [QuantumTTTEnv(self.cfg) for _ in range(num_envs)]

    def reset(self) -> np.ndarray:
        """Reset all envs, return stacked obs (N, 46)."""
        obs = np.stack([env.reset() for env in self.envs])
        return obs

    def get_phases(self) -> np.ndarray:
        """Return array of current phases per env."""
        return np.array([env.phase for env in self.envs], dtype=np.int32)

    def get_valid_actions_batch(self) -> list[list[int]]:
        """Return list of valid actions per env."""
        return [env.get_valid_actions() for env in self.envs]

    def get_current_players(self) -> np.ndarray:
        """Return array of current players per env."""
        return np.array([env.current_player for env in self.envs], dtype=np.int32)

    def step(self, actions: np.ndarray):
        """Step all envs. Returns (obs_batch, rewards, dones, infos, terminal_obs).

        For envs that finish, terminal_obs[i] contains the final observation
        (before auto-reset) and obs_batch[i] contains the fresh reset observation.
        For non-done envs, terminal_obs[i] is None.
        """
        obs_list = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = []
        terminal_obs = [None] * self.num_envs

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, done, info = env.step(int(action))
            rewards[i] = reward
            dones[i] = done
            infos.append(info)

            if done:
                terminal_obs[i] = obs
                obs = env.reset()

            obs_list.append(obs)

        obs_batch = np.stack(obs_list)
        return obs_batch, rewards, dones, infos, terminal_obs
