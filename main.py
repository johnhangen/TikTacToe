import argparse

from quantum_ttt.config import Config
from quantum_ttt.train import train
from quantum_ttt.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Quantum Tic-Tac-Toe RL")
    sub = parser.add_subparsers(dest="command")

    train_p = sub.add_parser("train")
    train_p.add_argument("--num-episodes", type=int, default=100_000)
    train_p.add_argument("--lr", type=float, default=1e-3)
    train_p.add_argument("--batch-size", type=int, default=64)
    train_p.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    train_p.add_argument("--resume", type=str, default=None, help="Path to .pt file to resume from")
    train_p.add_argument("--num-envs", type=int, default=32, help="Number of parallel envs for training")

    eval_p = sub.add_parser("evaluate")
    eval_p.add_argument("--model", type=str, default="policy_net.pt")
    eval_p.add_argument("--num-games", type=int, default=100)

    args = parser.parse_args()

    if args.command == "train":
        cfg = Config(
            num_episodes=args.num_episodes,
            lr=args.lr,
            batch_size=args.batch_size,
            num_envs=args.num_envs,
        )
        train(cfg, use_wandb=args.wandb, resume_from=args.resume)
    elif args.command == "evaluate":
        cfg = Config(eval_episodes=args.num_games)
        evaluate(model_path=args.model, config=cfg)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
