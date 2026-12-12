"""The promotion rule on hand-picked numbers: the bugs a staging run can't see (a flipped comparison, a wrong tolerance)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from gate import MAX_AUC_DROP, decide  # noqa: E402


def test_better_challenger_is_promoted():
    assert decide(0.81, 0.80, 0.74)


def test_small_drop_within_tolerance_is_promoted():
    assert decide(0.80 - MAX_AUC_DROP / 2, 0.80, 0.74)


def test_drop_beyond_tolerance_keeps_champion():
    assert not decide(0.80 - 2 * MAX_AUC_DROP, 0.80, 0.74)


def test_exact_tolerance_boundary_is_promoted():
    assert decide(0.795, 0.80, 0.74, max_drop=0.005)


def test_first_model_must_beat_baseline():
    assert decide(0.80, None, 0.74)
    assert not decide(0.70, None, 0.74)
