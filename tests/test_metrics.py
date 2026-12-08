import numpy as np
import pytest

from loadcast.metrics import coverage, mae, mean_pinball, nmae, pinball, rmse


def test_point_scores():
    y, f = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 1.0])
    assert mae(y, f) == pytest.approx(1.0)
    assert rmse(y, f) == pytest.approx(np.sqrt(5 / 3))
    assert nmae(y, f) == pytest.approx(3 / 6)


def test_pinball():
    y = np.array([0.0, 10.0])
    assert pinball(y, np.array([5.0, 5.0]), 0.9) == pytest.approx((0.1 * 5 + 0.9 * 5) / 2)
    assert pinball(y, y, 0.3) == 0.0
    assert pinball(y, np.full(2, 5.0), 0.5) == pytest.approx(0.5 * mae(y, np.full(2, 5.0)))


def test_mean_pinball_and_coverage():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    q = np.stack([y - 1, y, y + 1], axis=-1)
    assert mean_pinball(y, q, (0.1, 0.5, 0.9)) == pytest.approx((0.1 + 0 + 0.1) / 3)
    assert coverage(y, q[:, 0], q[:, 2]) == 1.0
    assert coverage(y, y + 0.5, y + 1) == 0.0
