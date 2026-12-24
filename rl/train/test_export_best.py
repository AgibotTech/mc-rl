import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tensorboard.backend.event_processing import event_accumulator
from torch.utils.tensorboard import SummaryWriter

from rl.train.export_best import pick_best


class CheckpointSelectionTest(unittest.TestCase):
    def test_best_checkpoint_before_last_scalar(self):
        with tempfile.TemporaryDirectory() as directory:
            with SummaryWriter(directory) as writer:
                for step, reward in enumerate([1.0, 5.0, 2.0]):
                    writer.add_scalar("Train/mean_reward", reward, step)
                    (Path(directory) / f"model_{step}.pt").touch()

            # Exercise the sampling limit without writing thousands of events.
            with patch.dict(event_accumulator.DEFAULT_SIZE_GUIDANCE, {event_accumulator.SCALARS: 1}):
                best = pick_best(directory, smooth_window=1)
            self.assertEqual(Path(best).name, "model_1.pt")
