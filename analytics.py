"""Historical risk statistics. No UI code."""
import numpy as np


def drawdown(r):
    """Fall from the highest value so far (starting capital counts as a peak)."""
    wealth = np.concatenate([[1.0], np.cumprod(1 + np.asarray(r))])
    return (wealth / np.maximum.accumulate(wealth) - 1)[1:]


def history_stats(r):
    r = np.asarray(r)
    annual = np.prod(1 + r) ** (252 / len(r)) - 1
    vol = r.std(ddof=1) * np.sqrt(252)
    return {"Annual return": annual, "Volatility": vol,
            "Maximum drawdown": min(0.0, drawdown(r).min()),
            "Sharpe (0% risk-free)": r.mean() * 252 / vol if vol else np.nan}
