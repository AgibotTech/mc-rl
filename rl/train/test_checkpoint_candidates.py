from pathlib import Path

import pytest
from torch.utils.tensorboard import SummaryWriter

from rl.train.export_best import pick_best


def write_rewards(directory, rewards):
    with SummaryWriter(str(directory)) as writer:
        for step, value in enumerate(rewards):
            writer.add_scalar("Train/mean_reward", value, step)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_skip_nonfinite_checkpoint_scores(tmp_path, bad):
    write_rewards(tmp_path, [1.0, bad, 2.0, 3.0, 4.0])
    for step in range(5):
        (tmp_path / f"model_{step}.pt").touch()
    best = pick_best(str(tmp_path), smooth_window=3)
    assert Path(best).name == "model_4.pt"


def test_skip_missing_files_and_directories(tmp_path):
    write_rewards(tmp_path, [1.0, 2.0, 3.0])
    (tmp_path / "model_0.pt").touch()
    (tmp_path / "model_1.pt").mkdir()
    (tmp_path / "model_002.pt").touch()
    assert Path(pick_best(str(tmp_path))).name == "model_0.pt"


@pytest.mark.parametrize("create_nan_checkpoint", [False, True])
def test_no_rankable_checkpoint(tmp_path, create_nan_checkpoint):
    write_rewards(tmp_path, [2.0, float("nan")])
    if create_nan_checkpoint:
        (tmp_path / "model_1.pt").touch()
    with pytest.raises(SystemExit):
        pick_best(str(tmp_path))
