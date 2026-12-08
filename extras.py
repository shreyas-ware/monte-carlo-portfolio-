"""Extra features. Keep next to monte_carlo.py.
Run: python extras.py SPY=60,TLT=40 SPY=50,QQQ=30,GLD=20 [--block 21]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import monte_carlo as mc


def load_returns(tickers, start="2006-01-01", max_age_hours=24):
    """Download caching: reuse a recent file; use an old one if downloading fails."""
    file = Path(f"cache_{'-'.join(sorted(tickers))}_{start}.csv")
    saved = file.exists()
    if saved and time.time() - file.stat().st_mtime < max_age_hours * 3600:
        return pd.read_csv(file, index_col=0, parse_dates=True)
    try:
        returns = mc.download_returns(list(tickers), start)
    except (Exception, SystemExit):
        if not saved:
            raise
        print("WARNING: download failed, using older cached data.")
        return pd.read_csv(file, index_col=0, parse_dates=True)
    returns.to_csv(file)
    return returns


def make_picks(n_history, paths=10_000, days=252, block=1, seed=42):
    """block=1 is the ordinary bootstrap; block=21 keeps month-long runs together."""
    if not 1 <= block <= n_history:
        raise ValueError("Block length must be between 1 and the history length.")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_history, size=(paths, int(np.ceil(days / block))))
    picks = (starts[..., None] + np.arange(block)) % n_history  # wraps at the end
    return picks.reshape(paths, -1)[:, :days]


def portfolio_series(returns, weights):
    return returns[list(weights)].to_numpy() @ np.array(list(weights.values()))


def historical_vs_simulated(r, block=1):
    """Compare real 1-year returns (overlapping windows) with simulated ones."""
    wealth = np.concatenate([[1.0], np.cumprod(1 + r)])
    real = wealth[252:] / wealth[:-252] - 1
    sim = np.prod(1 + r[make_picks(len(r), block=block)], axis=1) - 1
    return pd.DataFrame({"Historical": np.percentile(real, [5, 50, 95]),
                         "Simulated": np.percentile(sim, [5, 50, 95])},
                        index=["5th percentile", "Median", "95th percentile"])


def backtest(r, train=1260, block=1):
    """Simulate from the past 5 years only, then check the following unseen year."""
    rows = []
    for end in range(train, len(r) - 251, 252):
        past = r[end - train:end]
        sim = np.prod(1 + past[make_picks(train, 5000, block=block)], axis=1) - 1
        low, high = np.percentile(sim, [5, 95])
        actual = np.prod(1 + r[end:end + 252]) - 1
        rows.append((low, actual, high, actual < low))
    return pd.DataFrame(rows, columns=["sim_5th", "actual", "sim_95th", "below_5th"])


def compare(returns, portfolios, block=1, initial=100_000):
    """Several portfolios, all facing the same random dates."""
    picks = make_picks(len(returns), block=block)
    return {name: mc.summarize(
        mc.simulate(portfolio_series(returns, w), picks, initial)[:, -1], initial)
        for name, w in portfolios.items()}


def parse_many(texts):
    portfolios = {"100% SPY": {"SPY": 1.0}}
    for text in texts:
        portfolios[text] = mc.parse_portfolio(text.split(","))
    return portfolios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("portfolios", nargs="*", default=["SPY=60,TLT=40"])
    ap.add_argument("--block", type=int, default=1)
    args = ap.parse_args()
    portfolios = parse_many(args.portfolios)
    returns = load_returns({t for w in portfolios.values() for t in w})
    for name, stats in compare(returns, portfolios, args.block).items():
        print(f"\n{name}")
        for key, v in stats.items():
            print(f"  {key}: " + (f"{v:.1%}" if key.startswith("Chance") else f"${v:,.0f}"))
        r = portfolio_series(returns, portfolios[name])
        print(historical_vs_simulated(r, args.block).map("{:.1%}".format))
        test = backtest(r, block=args.block)
        if len(test):
            print(f"Backtest: {test.below_5th.sum()} of {len(test)} years fell below "
                  "the simulated 5th percentile (about 5% expected)")


if __name__ == "__main__":
    main()
