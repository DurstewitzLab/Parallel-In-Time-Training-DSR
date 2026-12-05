"""TensorBoard logging utilities."""

from pathlib import Path

import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter


class TensorBoardLogger:
    """Wrapper for TensorBoard logging."""

    def __init__(self, log_dir: str):
        """Initialize TensorBoard logger.

        Args:
            log_dir: Directory for TensorBoard logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.log_dir))

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value.

        Args:
            tag: Tag name for the scalar
            value: Scalar value to log
            step: Step number
        """
        self.writer.add_scalar(tag, value, step)

    def log_figure(self, tag: str, figure: plt.Figure, step: int, close: bool = True):
        """Log a matplotlib figure to TensorBoard.

        Args:
            tag: Tag name for the figure
            figure: Matplotlib figure object
            step: Step number
            close: Whether to close the figure after logging (default: True)
        """
        self.writer.add_figure(tag, figure, step)
        if close:
            plt.close(figure)

    def flush(self):
        """Flush the writer."""
        self.writer.flush()

    def close(self):
        """Close the writer."""
        self.writer.close()
