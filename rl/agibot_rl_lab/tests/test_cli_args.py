import argparse
import unittest
from types import SimpleNamespace

from rl.agibot_rl_lab.scripts.rsl_rl import cli_args


class ExperimentNameTest(unittest.TestCase):
    def parse(self, configured, *options):
        parser = argparse.ArgumentParser()
        parser.add_argument("--task", default="X2-Test-Play")
        cli_args.add_rsl_rl_args(parser)
        cfg = SimpleNamespace(experiment_name=configured, logger="tensorboard")
        return cli_args.update_rsl_rl_cfg(cfg, parser.parse_args(options))

    def test_explicit_experiment_name(self):
        cfg = self.parse("default", "--experiment_name", "trial", "--run_name", "v2")
        self.assertEqual(cfg.experiment_name, "trial")
        self.assertEqual(cfg.run_name, "v2")

    def test_implicit_experiment_name(self):
        self.assertEqual(self.parse("configured").experiment_name, "configured")
        self.assertEqual(self.parse("").experiment_name, "x2_test")
