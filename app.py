"""Monte Carlo Portfolio Lab. Run: python -m streamlit run app.py"""
import datetime as dt
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics
import extras
import monte_carlo as mc

PRESETS = {"60/40 Classic": "SPY=60,TLT=40", "S&P 500": "SPY=100",
           "Growth": "QQQ=60,SPY=40", "Diversified": "SPY=40,TLT=30,GLD=20,QQQ=10",
           "Custom": "SPY=50,QQQ=30,GLD=20"}
COLORS = ["#3FBF8F", "#C9A45C", "#6EA8FE", "#E07A5F", "#B8A1E3", "#8FA3AD"]

st.set_page_config("Monte Carlo Portfolio Lab", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@500&family=IBM+Plex+Sans:wght@400;600&display=swap');
html, body, p, label {font-family:'IBM Plex Sans',sans-serif}
h1,h2,h3 {font-family:'Newsreader',serif !important}
.hero {padding:2rem;border:1px solid #2A323D;border-radius:14px;margin-bottom:1rem;
 background:linear-gradient(120deg,#171C23 55%,#15342B)}
.hero h1 {margin:0;padding:0}
.tag {display:inline-block;border:1px solid #C9A45C;color:#C9A45C;border-radius:4px;
 padding:2px 10px;margin:8px 8px 0 0;font-size:.8rem}
[data-testid="stMetric"] {background:#171C23;border:1px solid #2A323D;border-radius:10px;
 padding:1rem;transition:border-color .2s}
[data-testid="stMetric"]:hover {border-color:#3FBF8F}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner="Loading market data")
def load(tickers, start):
    try:
        return extras.load_returns(tickers, start)
    except SystemExit as error:
        raise ValueError(str(error))


def show(fig, title, **layout):
    fig.update_layout(title=title, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", **layout)
    st.plotly_chart(fig, theme=None)


def csv(frame, name):
    st.download_button(f"Download {name} (CSV)", frame.to_csv().encode(), f"{name}.csv")


page = st.sidebar.radio("Page", ["Simulator", "Terms explained", "Methodology"])

if page == "Terms explained":
    st.title("Terms explained")
    terms = {
        "Monte Carlo simulation": "Creates thousands of possible years to show a range of outcomes, not one prediction.",
        "Historical returns": "The daily percentage changes that really happened. The past need not repeat.",
        "Bootstrap and the bell curve": "Bootstrap reuses real days. A normal (bell curve) model makes days from a formula and usually has too few extreme ones. Block bootstrap picks runs of neighbouring days.",
        "Value at risk (95%)": "The loss exceeded in only the worst 5% of simulated outcomes. It is not the worst possible loss.",
        "Expected shortfall (95%)": "The average loss within that worst 5%.",
        "Tail risk": "The chance of rare but very large losses.",
        "Correlation and diversification": "Correlation shows whether assets move together. Mixing assets that do not can reduce swings, but the relationship can change."}
    for term, meaning in terms.items():
        with st.expander(term):
            st.write(meaning)
    st.subheader("Try it: two assets, each with 20% volatility")
    rho = st.slider("Correlation", -1.0, 1.0, 0.0, 0.1)
    st.metric("Volatility of a 50/50 mix", f"{0.2 * np.sqrt((1 + rho) / 2):.1%}")
    st.stop()

if page == "Methodology":
    st.title("Methodology")
    st.markdown("""
- Daily returns come from Yahoo Finance through yfinance, using adjusted prices on dates shared by all assets.
- Whole dates are resampled, so assets keep their same-day relationship. Weights are rebalanced daily.
- Ordinary bootstrap draws single days. Block bootstrap draws consecutive runs, wrapping at the end of history.
- Volatility, drawdown and Sharpe ratio describe the historical series, not the simulation.

**Limitations:** no costs, taxes or inflation. Results depend on the date range and cannot include events absent from it. Percentiles are not guarantees.

**Disclaimer:** an educational project, not financial advice.""")
    st.stop()

st.markdown("""<div class="hero"><h1>Monte Carlo Portfolio Lab</h1>
<p>Explore uncertainty. Quantify risk. Build resilient portfolios.<br>
Resample real market history to see the range of outcomes for your mix of assets.</p>
<span class="tag">Historical bootstrap</span><span class="tag">10,000 scenarios</span>
<span class="tag">Multi-asset analysis</span></div>""", unsafe_allow_html=True)

side = st.sidebar
preset = side.selectbox("Preset portfolio", list(PRESETS))
with side.form("config"):
    base = mc.parse_portfolio(PRESETS[preset].split(","))
    tickers_text = st.text_input("Tickers", ", ".join(base), key=f"t{preset}")
    weights_text = st.text_input("Weights (%)", ", ".join(f"{w*100:g}" for w in base.values()),
                                 key=f"w{preset}")
    others = st.multiselect("Also compare", [p for p in PRESETS if p != "Custom"])
    initial = st.number_input("Initial investment ($)", 1000, 100_000_000, 100_000, 1000)
    n = st.select_slider("Simulations", [1000, 5000, 10000, 20000], 10000)
    days = st.slider("Horizon (trading days)", 21, 756, 252, 21)
    block = st.slider("Block length (1 = ordinary bootstrap)", 1, 63, 1)
    start = st.date_input("History from", dt.date(2006, 1, 1), dt.date(1990, 1, 1))
    end = st.date_input("History to", dt.date.today(), dt.date(1990, 1, 1))
    seed = st.number_input("Random seed", 0, 999999, 42)
    submitted = st.form_submit_button("Run simulation", type="primary")

cta = st.button("Run simulation", type="primary", key="hero")
if submitted or cta:
    st.session_state.cfg = (tickers_text, weights_text, others, initial, n, days, block,
                            start, end, seed)
if "cfg" not in st.session_state:
    st.info("Choose a portfolio in the sidebar, then run the simulation.")
    st.stop()
tickers_text, weights_text, others, initial, n, days, block, start, end, seed = st.session_state.cfg

try:
    names = [t.strip().upper() for t in tickers_text.split(",") if t.strip()]
    values = [v.strip() for v in weights_text.split(",") if v.strip()]
    if len(names) != len(values):
        raise ValueError("Enter one weight for each ticker.")
    if not all(re.fullmatch(r"[A-Z0-9.^=-]{1,15}", t) for t in names):
        raise ValueError("A ticker contains characters that are not allowed.")
    mine = mc.parse_portfolio([f"{t}={v}" for t, v in zip(names, values)])
    portfolios = {"Your portfolio": mine, "100% SPY": {"SPY": 1.0}}
    for p in others:
        portfolios[p] = mc.parse_portfolio(PRESETS[p].split(","))
    assets = tuple(sorted({t for w in portfolios.values() for t in w}))
    returns = load(assets, str(start)).loc[:str(end)]
    if len(returns) < 252:
        raise ValueError("Choose a date range with at least 252 trading days.")
except (Exception, SystemExit) as error:
    st.error(str(error))
    st.stop()

st.caption(f"Source: Yahoo Finance. {len(returns):,} daily returns, "
           f"{returns.index[0].date()} to {returns.index[-1].date()}.")
if returns.index[0].date() > start + dt.timedelta(days=10):
    st.warning("Shared history starts later than requested because an asset is newer.")

picks = extras.make_picks(len(returns), n, days, block, seed)
series = {k: extras.portfolio_series(returns, w) for k, w in portfolios.items()}
paths = {k: mc.simulate(r, picks, initial) for k, r in series.items()}
stats = {k: mc.summarize(p[:, -1], initial) for k, p in paths.items()}

st.subheader("Your portfolio at the end of the horizon")
cols = st.columns(3)
for i, (label, value) in enumerate(stats["Your portfolio"].items()):
    if label.startswith("Chance"):
        text, delta = f"{value:.1%}", None
    else:
        text = f"${value:,.0f}"
        change = value / initial if "loss" in label else value / initial - 1
        delta = f"{change:.1%} of capital" if "loss" in label else f"{change:+.1%}"
    help_text = ["Half of simulations end higher, half lower.", "Only 5% end below this.",
                 "Only 5% end above this.", "Share ending below the starting amount.",
                 "Loss exceeded in the worst 5%. Negative means a gain.",
                 "Average loss in the worst 5%."][i]
    cols[i % 3].metric(label, text, delta, delta_color="off", help=help_text)

sim_tab, compare_tab, history_tab = st.tabs(["Simulation", "Comparison", "History and risk"])
with sim_tab:
    who = st.selectbox("Portfolio", list(paths))
    percent = st.toggle("Show percentage return")
    count = st.slider("Sample paths shown", 0, 200, 100, 10)
    p = (paths[who] / initial - 1) * 100 if percent else paths[who]
    low, mid, high = np.percentile(p, [5, 50, 95], axis=0)
    fig = go.Figure([go.Scatter(y=row, line=dict(width=.5, color="rgba(160,170,180,.25)"),
                                showlegend=False, hoverinfo="skip") for row in p[:count]])
    fig.add_scatter(y=high, name="95th percentile", line=dict(color=COLORS[0]))
    fig.add_scatter(y=low, name="5th percentile", fill="tonexty",
                    fillcolor="rgba(63,191,143,.18)", line=dict(color=COLORS[0]))
    fig.add_scatter(y=mid, name="Median", line=dict(color=COLORS[1], width=3))
    show(fig, "Fan chart", xaxis_title="Trading day",
         yaxis_title="Return (%)" if percent else "Value ($)")
    csv(pd.DataFrame({"p5": low, "median": mid, "p95": high}), "fan_chart")
    ending = p[:, -1]
    fig = go.Figure(go.Histogram(x=ending, nbinsx=70, marker_color=COLORS[0]))
    fig.add_vline(x=0 if percent else initial, line_dash="dash", annotation_text="Break-even")
    show(fig, f"Ending outcomes: {stats[who]['Chance of losing money']:.1%} lose money")
    csv(pd.DataFrame({"ending": ending}), "ending_outcomes")

with compare_tab:
    table = pd.DataFrame({k: {**stats[k], **analytics.history_stats(series[k])} for k in series})
    shown = table.astype(object)
    for row in table.index:
        fmt = "{:.2f}" if row.startswith("Sharpe") else "{:.1%}" if row in (
            "Chance of losing money", "Annual return", "Volatility", "Maximum drawdown") else "${:,.0f}"
        shown.loc[row] = table.loc[row].map(fmt.format)
    st.table(shown)
    es = table.loc["95% expected shortfall (loss)"]
    st.info(f"{es.idxmax()} has the largest simulated expected shortfall. Its historical "
            f"volatility is {table.loc['Volatility', es.idxmax()]:.1%}. This measures "
            "downside risk only and does not make any portfolio best.")
    show(px.bar(table.loc[["95% value at risk (loss)", "95% expected shortfall (loss)"]].T,
                barmode="group", color_discrete_sequence=COLORS), "Downside comparison")
    csv(table, "comparison")
    report = (f"# Portfolio risk report\n\nWeights: {mine}\n\nData: {returns.index[0].date()} to "
              f"{returns.index[-1].date()}. Paths: {n}. Days: {days}. Block: {block}. Seed: {seed}."
              f"\n\n```\n{shown.to_string()}\n```\n\nSimulated from past data. Not financial advice.\n")
    st.download_button("Download risk report", report, "risk_report.md")

with history_tab:
    for title, frame in (
            ("Historical growth of 1", pd.DataFrame({k: np.cumprod(1 + r) for k, r in series.items()}, returns.index)),
            ("Historical drawdown", pd.DataFrame({k: analytics.drawdown(r) for k, r in series.items()}, returns.index))):
        show(px.line(frame, color_discrete_sequence=COLORS), title)
        csv(frame, title)
    left, right = st.columns(2)
    with left:
        show(px.pie(names=list(mine), values=list(mine.values()), hole=.65,
                    color_discrete_sequence=COLORS), "Your allocation")
    with right:
        show(px.imshow(returns.corr(), text_auto=".2f", zmin=-1, zmax=1,
                       color_continuous_scale="RdBu_r"), "Correlation")
    st.subheader("Model checks")
    st.write("Historical vs simulated one-year returns")
    st.table(extras.historical_vs_simulated(series["Your portfolio"], block).map("{:.1%}".format))
    test = extras.backtest(series["Your portfolio"], block=block)
    if len(test):
        st.write(f"Backtest: {test.below_5th.sum()} of {len(test)} years fell below the "
                 "simulated 5th percentile.")
        show(px.line(test[["sim_5th", "actual", "sim_95th"]]), "Rolling one-year backtest")
        csv(test, "backtest")
    csv(returns, "daily_returns")
