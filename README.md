# Monte Carlo Portfolio Lab

A Python and Streamlit app that estimates the range of one-year outcomes for a portfolio by resampling real daily returns.

## Preview
![Monte Carlo Portfolio Lab dashboard showing a 60/40 portfolio](screenshot.png)

## Features
- Ordinary and block bootstrap with a reproducible random seed
- Joint sampling of dates, which keeps same-day relationships between assets
- Median, percentiles, probability of loss, Value at Risk and Expected Shortfall
- Comparison with 100% SPY, historical drawdown, correlation and rolling backtest
- CSV and risk report downloads, plus a plain-English terms page

## Run locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py     # web app
python monte_carlo.py SPY=60 TLT=40   # command line
python -m pytest                   # tests
```
On Windows, use `py` if `python` is not recognised.

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `monte_carlo.py` | Core simulation and command-line tool |
| `extras.py` | Block bootstrap, caching and backtest |
| `analytics.py` | Historical risk statistics |
| `test_*.py` | Automated tests |

## Sample results
$100,000 over 252 trading days, 10,000 paths, ordinary bootstrap, seed 42, data from January 2006 to December 2026.

| Measure | 100% SPY | 60% SPY / 40% TLT |
|---|---|---|
| Median ending value | $110,830 | $108,275 |
| 95% Value at Risk | $19,570 | $10,122 |
| 95% Expected Shortfall | $26,045 | $14,418 |

**Model check:** for the 60/40 mix, 3 of 15 backtest years fell below the simulated 5th percentile, against about 5% expected. A 21-day block bootstrap did not improve this, so downside risk may be understated.

## Limitations
No costs, taxes or inflation. Weights are rebalanced daily. Results depend on the historical period used.

Data: Yahoo Finance through `yfinance`. Educational project, not financial advice.
