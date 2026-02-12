import numpy as np
from quantum_ttt.config import Config
from quantum_ttt.utils import render_board


WIN_LINES = [
    [0, 1, 2], [3, 4, 5], [6, 7, 8],  # rows
    [0, 3, 6], [1, 4, 7], [2, 5, 8],  # cols
    [0, 4, 8], [2, 4, 6],             # diags
]


class QuantumTTTEnv:
    """Quantum Tic-Tac-Toe environment.

    Internal board uses raw values:
        0=EMPTY, 1=red_cup, 2=blue_cup, 3=X(red), 4=O(blue)
    Observations are perspective-normalized to the current player.
    """

    def __init__(
        self,
        config: Config | None = None,
        initial_board: list[int] | np.ndarray | None = None,
        initial_player: int = 0,
        initial_phase: int = 0,
    ):
        self.cfg = config or Config()
        self.initial_board = (
            np.array(initial_board, dtype=np.int8) if initial_board is not None else None
        )
        self.initial_player = initial_player  # 0=red, 1=blue
        self.initial_phase = initial_phase    # 0=measure, 1=place
        self.board = np.zeros(9, dtype=np.int8)
        self.current_player = 0
        self.phase = 0
        self.steps = 0
        self.max_steps = 200  # safety limit to prevent infinite games

    def reset(self) -> np.ndarray:
        if self.initial_board is not None:
            self.board[:] = self.initial_board
        else:
            self.board[:] = 0
        self.current_player = self.initial_player
        self.phase = self.initial_phase
        self.steps = 0
        return self._get_obs()

    def get_valid_actions(self) -> list[int]:
        if self.phase == 0:
            return [0, 1]
        else:
            return [i for i in range(9) if self.board[i] == self.cfg.EMPTY]

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """Execute one step. Returns (obs, reward, done, info)."""
        info = {"valid": True}
        self.steps += 1

        # Safety: force draw if game goes too long
        if self.steps >= self.max_steps:
            return self._get_obs(), 0.0, True, info

        if self.phase == 0:
            return self._step_measure(action, info)
        else:
            return self._step_place(action, info)

    def _step_measure(self, action: int, info: dict):
        # Force measurement if no empty cells (can't place without collapsing first)
        no_empty = not any(self.board[i] == self.cfg.EMPTY for i in range(9))
        if no_empty:
            action = 1  # force collapse

        if action == 0:
            # No measure — go to place phase
            self.phase = 1
            return self._get_obs(), 0.0, False, info

        # action == 1: collapse
        self._collapse()
        winner = self._check_win()

        if winner is not None:
            # winner is raw value: 3=X(red wins), 4=O(blue wins)
            if winner == (3 if self.current_player == 0 else 4):
                reward = 1.0
            else:
                reward = -1.0
            return self._get_obs(), reward, True, info

        # Check draw: no empty cells and no winner
        if not any(self.board[i] == self.cfg.EMPTY for i in range(9)):
            return self._get_obs(), 0.0, True, info

        # Game continues — go to place phase
        self.phase = 1
        return self._get_obs(), 0.0, False, info

    def _step_place(self, action: int, info: dict):
        if action < 0 or action > 8 or self.board[action] != self.cfg.EMPTY:
            info["valid"] = False
            return self._get_obs(), 0.0, False, info

        # Place current player's cup
        cup_val = 1 if self.current_player == 0 else 2  # red_cup or blue_cup
        self.board[action] = cup_val

        # Switch player, go to measure phase
        self.current_player = 1 - self.current_player
        self.phase = 0
        return self._get_obs(), 0.0, False, info

    def _collapse(self):
        """Collapse all cups with 50/50 chance."""
        for i in range(9):
            if self.board[i] == 1:  # red cup
                self.board[i] = 3 if np.random.random() < 0.5 else 0  # X or empty
            elif self.board[i] == 2:  # blue cup
                self.board[i] = 4 if np.random.random() < 0.5 else 0  # O or empty

    def _check_win(self):
        """Check for winner. Returns raw symbol value (3 or 4) or None."""
        for line in WIN_LINES:
            vals = [self.board[i] for i in line]
            if vals[0] == vals[1] == vals[2]:
                if vals[0] == 3:
                    return 3  # X wins (red)
                elif vals[0] == 4:
                    return 4  # O wins (blue)
        return None

    def _get_obs(self) -> np.ndarray:
        """Return 46-dim observation normalized to current player's perspective."""
        obs = np.zeros(46, dtype=np.float32)

        for i in range(9):
            raw = self.board[i]
            if raw == 0:
                normalized = 0
            elif self.current_player == 0:  # red's perspective
                # red_cup=1->MY_CUP(1), blue_cup=2->OPP_CUP(2), X=3->MY_SYM(3), O=4->OPP_SYM(4)
                normalized = raw
            else:  # blue's perspective
                if raw == 1:    # red_cup -> opponent's cup
                    normalized = 2
                elif raw == 2:  # blue_cup -> my cup
                    normalized = 1
                elif raw == 3:  # X (red's symbol) -> opponent's symbol
                    normalized = 4
                elif raw == 4:  # O (blue's symbol) -> my symbol
                    normalized = 3
                else:
                    normalized = 0

            # One-hot encode (5 categories) at position i*5
            obs[i * 5 + normalized] = 1.0

        # Phase bit
        obs[45] = float(self.phase)
        return obs

    def render(self) -> str:
        return render_board(self.board)
