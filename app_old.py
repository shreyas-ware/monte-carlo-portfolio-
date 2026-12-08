"""Run: python -m streamlit run app.py"""
import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import extras
import monte_carlo as mc

TERMS = {
    "Portfolio": "The mix of investments you hold, such as 60% shares and 40% bonds.",
    "Ticker": "A short code for an investment. SPY follows 500 large US companies, TLT holds long-term US government bonds, QQQ follows 100 large Nasdaq companies and GLD follows gold.",
    "Return": "How much the value went up or down, as a percentage.",
    "Monte Carlo simulation": "Trying thousands of possible futures to see the range of what could happen.",
    "Bootstrap": "Building each pretend year by picking real past days at random.",
    "Block bootstrap": "The same, but picking runs of neighbouring days, such as a month at a time.",
    "Median": "The middle result: half are better and half are worse.",
    "5th percentile": "A bad case: only 5 in 100 simulated years end lower.",
    "95th percentile": "A good case: only 5 in 100 simulated years end higher.",
    "95% value at risk": "With $100,000, a value of $10,000 means 5 in 100 simulated years lose more than $10,000. It is not the worst possible loss.",
    "95% expected shortfall": "The average loss across those worst 5 in 100 years.",
    "Correlation": "Whether two investments tend to move together (near 1), in opposite directions (near -1) or with little link (near 0).",
    "Backtest": "Checking the method against years it had not seen.",
}


def png(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def chart(fig, filename):
    image = png(fig)
    st.image(image)
    st.download_button("Download chart (PNG)", image, filename, "image/png", key=filename)


def data(frame, filename):
    st.download_button("Download data (CSV)", frame.to_csv().encode(), filename,
                       "text/csv", key=filename)


page = st.sidebar.radio("Page", ["Simulator", "Terms explained"])

if page == "Terms explained":
    st.title("Terms explained")
    for term, meaning in TERMS.items():
        st.markdown(f"**{term}**: {meaning.replace('$', chr(92) + '$')}")
    st.info("These results are based on past prices. They are not a forecast or financial advice.")
    st.stop()

st.title("Monte Carlo portfolio simulator")
text = st.text_area("Portfolios, one per line", "SPY=60,TLT=40\nSPY=50,QQQ=30,GLD=20")
block = st.slider("Block length in days (1 = ordinary bootstrap)", 1, 63, 1)

# Remember the request, so results stay on screen after a download.
if st.button("Run simulation"):
    st.session_state.run = (text, block)
if "run" not in st.session_state:
    st.stop()
text, block = st.session_state.run

try:
    portfolios = extras.parse_many([x.strip() for x in text.splitlines() if x.strip()])
    returns = extras.load_returns({t for w in portfolios.values() for t in w})
except (Exception, SystemExit) as error:
    st.error(str(error))
    st.stop()

st.subheader("One-year results for $100,000")
table = extras.compare(returns, portfolios, block)
st.table({name: {k: f"{v:.1%}" if k.startswith("Chance") else f"${v:,.0f}"
                 for k, v in s.items()} for name, s in table.items()})
data(pd.DataFrame(table), "results.csv")
data(returns, "daily_returns.csv")

picks = extras.make_picks(len(returns), block=block)
for i, (name, weights) in enumerate(portfolios.items(), 1):
    st.subheader(name)
    r = extras.portfolio_series(returns, weights)
    end = mc.simulate(r, picks, 100_000)[:, -1]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(end, bins=60)
    ax.xaxis.set_major_formatter(mc.money)
    ax.set(title=f"{name}: value after one year", ylabel="Number of paths")
    chart(fig, f"histogram_{i}.png")
    data(pd.DataFrame({"ending_value": end}), f"ending_values_{i}.csv")

    st.write("Historical vs simulated one-year returns")
    check = extras.historical_vs_simulated(r, block)
    st.table(check.map("{:.1%}".format))
    data(check, f"historical_vs_simulated_{i}.csv")

    test = extras.backtest(r, block=block)
    if len(test):
        st.write(f"Rolling backtest: {test.below_5th.sum()} of {len(test)} years "
                 "fell below the simulated 5th percentile.")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(test[["sim_5th", "actual", "sim_95th"]],
                label=["Simulated 5th", "Actual", "Simulated 95th"])
        ax.set(title=f"{name}: rolling backtest", xlabel="Test year number",
               ylabel="One-year return (0.1 = 10%)")
        ax.legend()
        chart(fig, f"backtest_{i}.png")
        data(test, f"backtest_{i}.csv")