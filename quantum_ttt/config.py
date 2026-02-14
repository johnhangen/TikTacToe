from dataclasses import dataclass


@dataclass
class Config:
    # Cell encoding (raw board values)
    EMPTY: int = 0
    RED_CUP: int = 1
    BLUE_CUP: int = 2
    X: int = 3  # red's collapsed symbol
    O: int = 4  # blue's collapsed symbol

    # Perspective-normalized encoding
    MY_CUP: int = 1
    OPP_CUP: int = 2
    MY_SYMBOL: int = 3
    OPP_SYMBOL: int = 4

    # Observation
    obs_dim: int = 46  # 9 cells * 5 one-hot + 1 phase bit

    # Network
    hidden_size: int = 64
    num_hidden_layers: int = 2
    dropout: float = 0.1

    # Training
    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.9995
    buffer_size: int = 100_000
    batch_size: int = 64
    num_envs: int = 32
    target_sync_steps: int = 1000
    tau: float = 0.005  # soft update coefficient for target net
    grad_clip: float = 1.0  # max gradient norm
    num_episodes: int = 10000
    per_alpha: float = 0.6  # prioritization exponent (0=uniform, 1=full)
    per_beta_start: float = 0.4  # initial importance-sampling exponent
    per_beta_end: float = 1.0  # final IS exponent (annealed over training)

    # Evaluation
    eval_interval: int = 1000
    eval_episodes: int = 100

    # Logging
    log_interval: int = 100
    rolling_window: int = 500
