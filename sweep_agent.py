import wandb
from quantum_ttt.config import Config
from quantum_ttt.train import train


def main():
    wandb.init()
    c = wandb.config

    cfg = Config(
        lr=c.lr,
        gamma=c.gamma,
        hidden_size=c.hidden_size,
        num_hidden_layers=c.num_hidden_layers,
        batch_size=c.batch_size,
        tau=c.tau,
        epsilon_decay=c.epsilon_decay,
        per_alpha=c.per_alpha,
        per_beta_start=c.per_beta_start,
        num_episodes=c.num_episodes,
        num_envs=c.num_envs,
    )

    train(cfg, use_wandb=True)


if __name__ == "__main__":
    main()
