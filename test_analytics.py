import numpy as np
import pytest

import analytics
import extras
import monte_carlo as mc


def test_drawdown():
    assert analytics.drawdown([-0.1, 0.5, -0.2]) == pytest.approx([-0.1, 0, -0.2])


def test_var_and_shortfall():
    s = mc.summarize(np.arange(1, 101) * 1.0, 100)
    assert s["95% value at risk (loss)"] == pytest.approx(94.05)
    assert s["95% expected shortfall (loss)"] == pytest.approx(97)


def test_seed_reproducible():
    assert np.array_equal(extras.make_picks(500, 10, 20, seed=7),
                          extras.make_picks(500, 10, 20, seed=7))
