import numpy as np
from collections import deque


CELL_STR = {
    0: "   ",
    1: "[R]",
    2: "[B]",
    3: " X ",
    4: " O ",
}


def render_board(board: np.ndarray) -> str:
    """Render raw board (9,) as an ASCII grid."""
    lines = []
    lines.append("    0   1   2")
    lines.append("  +---+---+---+")
    for row in range(3):
        cells = "|".join(CELL_STR[int(board[row * 3 + c])] for c in range(3))
        lines.append(f"{row} |{cells}|")
        lines.append("  +---+---+---+")
    return "\n".join(lines)


class RollingAverage:
    """Track a rolling average over a fixed window."""

    def __init__(self, window: int = 500):
        self.window = window
        self.values: deque[float] = deque(maxlen=window)

    def add(self, value: float):
        self.values.append(value)

    @property
    def mean(self) -> float:
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)

    def __len__(self) -> int:
        return len(self.values)
