"""Run: python -m pytest"""
import numpy as np
import pytest

import extras
import monte_carlo as mc


def test_weights():
    assert mc.parse_portfolio(["spy=60", "TLT=40"]) == {"SPY": 0.6, "TLT": 0.4}


@pytest.mark.parametrize("bad", [["SPY=50"], ["SPY"], ["SPY=-1", "TLT=101"], ["SPY=nan"]])
def test_bad_input(bad):
    with pytest.raises(SystemExit):
        mc.parse_portfolio(bad)


def test_compounding():
    paths = mc.simulate(np.array([0.1]), np.zeros((1, 2), dtype=int), 100)
    assert paths[0] == pytest.approx([100, 110, 121])


def test_blocks_are_consecutive():
    picks = extras.make_picks(100, paths=5, days=50, block=10)
    assert picks.shape == (5, 50)
    assert np.all(np.diff(picks[:, :10], axis=1) % 100 == 1)


def test_backtest_flat_market():
    result = extras.backtest(np.zeros(2000))
    assert len(result) == 2 and not result.below_5th.any()
