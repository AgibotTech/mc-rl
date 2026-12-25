"""Check batch cleanup with a temporary config and no training process."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl.train import batch_train


class BatchRestoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "velocity_env_cfg.py"
        self.original = b"# original\r\n"
        self.path.write_bytes(self.original)
        config = patch.object(batch_train, "CFG_FILE", self.path)
        config.start()
        self.addCleanup(config.stop)

    def run_batch(self, failure=None):
        def apply(exp):
            self.path.write_text(exp["name"])

        with patch.object(batch_train, "apply_config", apply), \
             patch.object(batch_train, "verify_config", return_value=True), \
             patch.object(batch_train, "run_training", side_effect=failure, return_value=0) as train, \
             patch.object(batch_train, "log"):
            batch_train.main()
        return train.call_count

    def test_interrupted_training(self):
        for error in (KeyboardInterrupt, OSError):
            with self.subTest(error=error):
                with self.assertRaises(error):
                    self.run_batch(error)
                self.assertEqual(self.path.read_bytes(), self.original)

    def test_normal_completion(self):
        self.assertEqual(self.run_batch(), len(batch_train.EXPERIMENTS))
        self.assertEqual(self.path.read_bytes(), self.original)
