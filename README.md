# Quantum Tic-Tac-Toe

A Quantum Tic-Tac-Toe game where pieces exist in superposition until measured. An AI opponent is trained via DQN self-play.

## How It Works

Each cell starts as a "cup" (superposition). On your turn you choose to **skip** or **collapse** (measure phase), then **place** a piece on an empty cell. Collapsing resolves cups into definite X/O pieces. First to three in a row wins.

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
python main.py
```

Trains a Dual-Head DQN via self-play. Logs to [Weights & Biases](https://wandb.ai) if installed. Saves `policy_net.pt` on completion.

## Play

```bash
python play_gui.py
```

### GUI Features

- **AI Difficulty Slider** -- adjust from Hard (epsilon=0) to Easy (epsilon=0.5)
- **Play as Blue** -- toggle to swap sides; AI moves first as Red
- **Watch AI vs AI** -- observe two AIs play each other
- **Undo** -- revert moves (pops back to your last turn)
- **Collapse Animation** -- cells blink and glow when a collapse resolves
- **Q-Value Overlay** -- visualize the AI's action evaluations
- **Board Editor** -- set up custom positions and play from there

## Project Structure

```
quantum_ttt/
  config.py    - hyperparameters
  env.py       - Quantum TTT environment
  model.py     - Dual-Head DQN + action selection
  train.py     - training loop
  replay_buffer.py
main.py        - entry point for training
play_gui.py    - Pygame GUI
```
