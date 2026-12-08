#!/usr/bin/env python3
"""
Monte Carlo portfolio simulator (bootstrap method).

Setup:   pip install yfinance numpy pandas matplotlib
Run:     python monte_carlo.py                       (compares 60% SPY / 40% TLT with SPY)
         python monte_carlo.py SPY=60 TLT=40
         python monte_carlo.py SPY=50 QQQ=30 GLD=20
Options: python monte_carlo.py --help
"""
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from matplotlib.ticker import FuncFormatter

BENCHMARK = "SPY"
COLORS = ["#2a78d6", "#eb6834"]  # benchmark = blue, your portfolio = orange
money = FuncFormatter(lambda x, _: f"${x / 1000:,.0f}k")


def step(title, text):
    """Print a heading and a plain-English explanation of what happens next."""
    print(f"\n=== {title} ===\n{text}\n")


# ---------------------------------------------------------------- input
def parse_portfolio(items):
    """Turn ['SPY=60', 'TLT=40'] into {'SPY': 0.6, 'TLT': 0.4}."""
    weights = {}
    for item in items:
        try:
            ticker, value = item.split("=")
            ticker, value = ticker.strip().upper(), float(value.strip().rstrip("%"))
        except ValueError:
            sys.exit(f"Could not read '{item}'. Use TICKER=WEIGHT, for example SPY=60 TLT=40")
        if not ticker or not np.isfinite(value) or value < 0:
            sys.exit(f"Bad entry '{item}': weights must be zero or positive numbers.")
        if ticker in weights:
            sys.exit(f"{ticker} is listed twice.")
        weights[ticker] = value
    total = sum(weights.values())
    if abs(total - 100) < 0.01:
        return {t: w / 100 for t, w in weights.items()}
    if abs(total - 1) < 0.0001:
        return weights
    sys.exit(f"Weights add up to {total:g}. They must add up to 100 (or 1.0).")


# ---------------------------------------------------------------- step 1
def download_returns(tickers, start):
    """Daily returns for all tickers, on exactly the same dates."""
    
    
    
    prices = pd.read_csv("prices.csv", index_col=0, parse_dates=True).loc[start:]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    missing = [t for t in tickers if t not in prices or prices[t].isna().all()]
    if missing:
        sys.exit(f"No data for: {', '.join(missing)}. Check the ticker names and try again.")

    # If the US market is still open, today's price is not a finished day.
    now = pd.Timestamp.now(tz="America/New_York")
    if prices.index[-1].date() == now.date() and now.hour < 16:
        prices = prices.iloc[:-1]

    # Keep only days on which EVERY asset has a price.
    prices = prices[tickers].dropna()
    if len(prices) < 253:
        sys.exit("Less than one year of shared price history; choose older tickers.")
    if prices.index[0] > pd.Timestamp(start) + pd.Timedelta(days=10):
        print(f"WARNING: shared history only begins {prices.index[0].date()} (a ticker is "
              "newer than the start date). BOTH portfolios use this shorter window, which "
              "may leave out crashes such as 2008.")
    return prices.pct_change().dropna()


# ---------------------------------------------------------------- step 2
def simulate(daily_returns, picks, initial):
    """
    daily_returns: 1-D array of one portfolio's historical daily returns.
    picks: (paths, days) array of random row numbers into that history.
    Returns portfolio values, shape (paths, days + 1), starting at `initial`.
    """
    growth = np.cumprod(1 + daily_returns[picks], axis=1)  # compound day by day
    start = np.ones((len(picks), 1))
    return initial * np.hstack([start, growth])


# ---------------------------------------------------------------- step 3
def summarize(ending, initial):
    p5, median, p95 = np.percentile(ending, [5, 50, 95])
    n_worst = max(1, int(round(0.05 * len(ending))))
    worst = np.sort(ending)[:n_worst]
    return {
        "Median ending value": median,
        "5th percentile": p5,
        "95th percentile": p95,
        "Chance of losing money": np.mean(ending < initial),
        "95% value at risk (loss)": initial - p5,
        "95% expected shortfall (loss)": initial - worst.mean(),
    }


def print_table(results):
    print(f"{'':32}" + "".join(f"{name[:24]:>26}" for name in results))
    for key in next(iter(results.values())):
        row = f"{key:32}"
        for stats in results.values():
            v = stats[key]
            text = f"{v:.1%}" if key.startswith("Chance") else f"${v:,.0f}"
            row += f"{text:>26}"
        print(row)


def normal_check(returns, picks, initial):
    """Show how real daily returns differ from a bell curve."""
    for name, r in returns.items():
        mu, sd = r.mean(), r.std(ddof=1)
        extreme = int(np.sum(np.abs(r - mu) > 4 * sd))
        expected = len(r) * 6.334e-5  # normal chance of being more than 4 sd away
        kurt = pd.Series(r).kurt()
        print(f"{name}")
        print(f"  Days more than 4 standard deviations from average: {extreme} "
              f"(a bell curve predicts about {expected:.1f})")
        print(f"  Worst real day: {r.min():.1%}, which is {(r.min() - mu) / sd:.1f} "
              "standard deviations")
        print(f"  Excess kurtosis: {kurt:.1f} (a bell curve has 0)")

        # Same simulation, but with made-up bell-curve returns, for comparison.
        rng = np.random.default_rng(1)
        fake = np.maximum(rng.normal(mu, sd, size=picks.shape), -1.0)
        normal_end = initial * np.prod(1 + fake, axis=1)
        real_end = initial * np.prod(1 + r[picks], axis=1)
        for label, end in (("bootstrap", real_end), ("bell curve", normal_end)):
            s = summarize(end, initial)
            print(f"  One-year 95% VaR / shortfall, {label:10}: "
                  f"${s['95% value at risk (loss)']:,.0f} / "
                  f"${s['95% expected shortfall (loss)']:,.0f}")


# ---------------------------------------------------------------- step 4
def style(ax):
    ax.grid(color="#e5e5e2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def fan_chart(paths, initial, rng):
    fig, axes = plt.subplots(1, len(paths), figsize=(7 * len(paths), 5),
                             sharey=True, squeeze=False)
    sample = None
    for ax, color, (name, p) in zip(axes[0], COLORS, paths.items()):
        if sample is None:  # same 100 scenarios in every panel
            sample = rng.choice(len(p), size=min(100, len(p)), replace=False)
        days = np.arange(p.shape[1])
        low, mid, high = np.percentile(p, [5, 50, 95], axis=0)
        ax.plot(days, p[sample].T, color="#8a8a85", linewidth=0.5, alpha=0.3)
        ax.fill_between(days, low, high, color=color, alpha=0.25, label="5th to 95th percentile")
        ax.plot(days, mid, color=color, linewidth=2.5, label="Median")
        ax.axhline(initial, color="#333333", linestyle="--", linewidth=1, label="Starting value")
        ax.set_title(name)
        ax.set_xlabel("Trading day")
        ax.yaxis.set_major_formatter(money)
        ax.legend(loc="upper left", frameon=False)
        style(ax)
    axes[0][0].set_ylabel("Portfolio value")
    fig.suptitle("One year of simulated paths (grey lines: 100 samples)")
    fig.tight_layout()
    fig.savefig("fan_chart.png", dpi=150)


def histogram(endings, initial):
    fig, axes = plt.subplots(len(endings), 1, figsize=(10, 3.8 * len(endings)),
                             sharex=True, sharey=True, squeeze=False)
    everything = np.concatenate(list(endings.values()))
    bins = np.linspace(everything.min(), everything.max(), 80)
    for ax, color, (name, end) in zip(axes[:, 0], COLORS, endings.items()):
        ax.hist(end, bins=bins, color=color)
        ax.axvline(initial, color="#333333", linestyle="--", linewidth=1.2, label="Starting value")
        ax.axvline(np.median(end), color="#111111", linewidth=1.5, label="Median")
        ax.axvline(np.percentile(end, 5), color="#d03b3b", linewidth=1.5, label="5th percentile")
        ax.set_title(name)
        ax.set_ylabel("Number of paths")
        ax.xaxis.set_major_formatter(money)
        ax.legend(frameon=False)
        style(ax)
    axes[-1, 0].set_xlabel("Value after one year")
    fig.tight_layout()
    fig.savefig("histogram.png", dpi=150)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Bootstrap Monte Carlo portfolio simulator")
    ap.add_argument("portfolio", nargs="*", default=["SPY=60", "TLT=40"],
                    help="TICKER=WEIGHT pairs, e.g. SPY=60 TLT=40")
    ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--paths", type=int, default=10_000)
    ap.add_argument("--days", type=int, default=252)
    ap.add_argument("--initial", type=float, default=100_000)
    ap.add_argument("--seed", type=int, default=42, help="same seed = same results")
    ap.add_argument("--no-show", action="store_true", help="save charts without opening windows")
    args = ap.parse_args()
    if args.paths < 1 or args.days < 1 or args.initial <= 0:
        sys.exit("--paths, --days and --initial must be positive.")

    weights = parse_portfolio(args.portfolio)
    tickers = list(dict.fromkeys([BENCHMARK, *weights]))

    step("Step 1: Download prices",
         "We fetch daily closing prices, adjusted for dividends and splits, and turn them\n"
         "into daily returns (the percentage change from one trading day to the next).")
    returns = download_returns(tickers, args.start)
    print(f"{len(returns):,} daily returns for {', '.join(tickers)}, "
          f"{returns.index[0].date()} to {returns.index[-1].date()}")
    if len(tickers) > 1:
        print("\nCorrelation between daily returns (1 = move together, -1 = opposite):")
        print(returns.corr().round(2).to_string())

    # One daily-return series per portfolio. Weights are reset every day
    # ("daily rebalancing"), so a 60/40 mix stays 60/40 all year.
    series = {"100% SPY": returns[BENCHMARK].to_numpy()}
    if weights.get(BENCHMARK, 0) < 0.9999:
        name = " / ".join(f"{w:.0%} {t}" for t, w in weights.items() if w > 0)
        mix = np.array([weights[t] for t in weights])
        series[name] = returns[list(weights)].to_numpy() @ mix

    step("Step 2: Bootstrap the simulated years",
         f"For each of {args.paths:,} paths we draw {args.days} real historical days at random,\n"
         "with replacement (a day can be drawn twice), and compound their returns.\n"
         "We draw whole DATES, so all assets get their return from the same day. That keeps\n"
         "their correlations. Every portfolio also faces the same random dates (fair test).")
    rng = np.random.default_rng(args.seed)
    picks = rng.integers(0, len(returns), size=(args.paths, args.days))
    paths = {n: simulate(r, picks, args.initial) for n, r in series.items()}
    endings = {n: p[:, -1] for n, p in paths.items()}

    step("Step 3: Measure the results",
         "Median: half of the years end above this, half below.\n"
         "5th / 95th percentile: only 1 year in 20 ends below / above these.\n"
         "95% value at risk: the loss that is exceeded in only the worst 5% of years.\n"
         "95% expected shortfall: the AVERAGE loss within that worst 5%.\n"
         "(A negative loss would mean that even this bad case made money.)")
    print_table({n: summarize(e, args.initial) for n, e in endings.items()})

    step("Why bootstrap instead of assuming a normal (bell-curve) distribution?",
         "Real markets have 'fat tails': huge up and down days happen far more often than\n"
         "a bell curve allows. Bootstrapping reuses what really happened, so those days, and\n"
         "any lopsidedness, are included without choosing a formula. Limits: it shuffles\n"
         "days, so it loses the way turbulent days cluster together (real bad years can be\n"
         "worse than shown), and it cannot invent anything that is not in the history.\n"
         "Over a full year the two methods can give similar totals, because many days\n"
         "average out. Compare for yourself:")
    normal_check(series, picks, args.initial)

    step("Step 4: Draw the charts", "Saved as fan_chart.png and histogram.png in the current folder.")
    fan_chart(paths, args.initial, rng)
    histogram(endings, args.initial)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
