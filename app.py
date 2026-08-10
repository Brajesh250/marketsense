"""MarketSense AI - Streamlit application.

Six pages: market news overview, sentiment analytics, news-to-market reaction,
the ML lab where the market-only and market-plus-sentiment models are compared,
a live headline analyzer, and methodology.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import (
    DISCLAIMER,
    REPORT_DIR,
    SENTIMENT_MODEL_REPORT,
    STRONG_NEGATIVE_THRESHOLD,
    STRONG_POSITIVE_THRESHOLD,
)
from src.data.loaders import (
    SnapshotMissingError,
    available_tickers,
    fetch_live_headlines,
    load_headline_sample,
    load_news_daily,
    load_prices,
    snapshot_metadata,
)
from src.evaluation.explainability import group_importance_share, top_features
from src.evaluation.metrics import roc_points
from src.evaluation.reaction import (
    contemporaneous_vs_forward,
    event_study,
    news_volume_vs_volatility,
    returns_by_sentiment,
    sentiment_bucket,
    sentiment_return_correlation,
    sentiment_spread_test,
    ticker_sentiment_ranking,
)
from src.features.dataset import build_dataset
from src.models.experiment import GROUP_LABELS, run_experiment
from src.sentiment.base import clean_text
from src.sentiment.engines import LexiconEngine, TrainedModelEngine, VaderEngine
from src.visualization import charts
from src.visualization.theme import INK_MUTED, STATUS_CRITICAL, STATUS_GOOD, STATUS_WARNING

st.set_page_config(
    page_title="MarketSense AI",
    page_icon="newspaper",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  div[data-testid="stMetricValue"] {font-size: 1.42rem;}
  div[data-testid="stMetricLabel"] {color: #898781;}
  .ms-hero {
    border: 1px solid rgba(255,255,255,0.10); border-radius: 12px;
    padding: 1.1rem 1.3rem; margin-bottom: 1.2rem; background: #1a1a19;
  }
  .ms-hero h1 {margin: 0 0 .25rem 0; font-size: 1.55rem; color: #ffffff;}
  .ms-hero p {margin: 0; color: #c3c2b7; font-size: .92rem;}
  .ms-note {
    border-left: 3px solid #3987e5; padding: .55rem .9rem; margin: .6rem 0 1rem 0;
    background: rgba(57,135,229,0.07); border-radius: 0 8px 8px 0;
    color: #c3c2b7; font-size: .87rem;
  }
  .ms-warn {
    border-left: 3px solid #fab219; padding: .55rem .9rem; margin: .6rem 0 1rem 0;
    background: rgba(250,178,25,0.07); border-radius: 0 8px 8px 0;
    color: #c3c2b7; font-size: .87rem;
  }
  .ms-find {
    border-left: 3px solid #199e70; padding: .7rem 1rem; margin: .8rem 0 1.1rem 0;
    background: rgba(25,158,112,0.08); border-radius: 0 8px 8px 0;
    color: #e8e8e2; font-size: .92rem;
  }
  .ms-card {
    border: 1px solid rgba(255,255,255,0.09); border-radius: 10px;
    padding: .7rem .9rem; margin-bottom: .55rem; background: #1a1a19;
  }
  .ms-card .txt {color: #e8e8e2; font-size: .89rem; line-height: 1.45;}
  .ms-card .meta {color: #898781; font-size: .75rem; margin-top: .35rem;}
  .ms-tag {
    display: inline-block; padding: .1rem .5rem; border-radius: 999px;
    font-size: .68rem; font-weight: 700; letter-spacing: .03em; margin-right: .4rem;
  }
  footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SENTIMENT_TAG_COLORS = {
    "positive": STATUS_GOOD,
    "negative": STATUS_CRITICAL,
    "neutral": STATUS_WARNING,
}


# ---------------------------------------------------------------------------
# Cached access
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading news data...")
def cached_news() -> pd.DataFrame:
    """Per-ticker, per-session news aggregates."""
    return load_news_daily()


@st.cache_data(show_spinner=False)
def cached_prices() -> pd.DataFrame:
    """Per-ticker market features and forward returns."""
    return load_prices()


@st.cache_data(show_spinner=False)
def cached_headlines() -> pd.DataFrame:
    """Illustrative sample of individual messages."""
    return load_headline_sample()


@st.cache_data(show_spinner=False)
def cached_metadata() -> dict:
    """Snapshot provenance metadata."""
    return snapshot_metadata()


@st.cache_data(show_spinner=False)
def cached_tickers() -> list[str]:
    """Tickers with both news and price coverage."""
    return available_tickers()


@st.cache_data(show_spinner=False)
def cached_reports() -> tuple[dict, dict]:
    """Pre-computed experiment and sentiment-benchmark reports, if present."""
    experiment: dict = {}
    sentiment: dict = {}
    path = REPORT_DIR / "experiment_results.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            experiment = json.load(handle)
    if SENTIMENT_MODEL_REPORT.exists():
        with SENTIMENT_MODEL_REPORT.open("r", encoding="utf-8") as handle:
            sentiment = json.load(handle)
    return experiment, sentiment


@st.cache_data(show_spinner="Joining news and market data...")
def cached_dataset_frame(horizon: int) -> tuple[pd.DataFrame, list[str], list[str], str]:
    """The joined modelling panel, returned as plain objects so it caches well."""
    dataset = build_dataset(horizon=horizon)
    return (
        dataset.frame,
        dataset.market_features,
        dataset.sentiment_features,
        dataset.target_column,
    )


@st.cache_resource(show_spinner="Training market-only and sentiment models...")
def cached_experiment(horizon: int, model_keys: tuple[str, ...], n_bootstrap: int):
    """Run the feature-group experiment and cache the fitted result."""
    dataset = build_dataset(horizon=horizon)
    return dataset, run_experiment(
        dataset, model_keys=list(model_keys), n_bootstrap=n_bootstrap
    )


@st.cache_resource(show_spinner=False)
def cached_engines() -> dict:
    """Sentiment engines available in this environment."""
    engines: dict = {"VADER (general purpose)": VaderEngine(),
                     "Loughran-McDonald (finance lexicon)": LexiconEngine()}
    try:
        engines["Trained finance classifier (PhraseBank)"] = TrainedModelEngine.load()
    except Exception:  # noqa: BLE001 - optional artefact
        pass
    return engines


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    """Render a row of Streamlit metrics from (label, value, help) tuples."""
    columns = st.columns(len(items))
    for column, (label, value, helptext) in zip(columns, items):
        column.metric(label, value, help=helptext)


def sentiment_tag(label: str) -> str:
    """Return an HTML tag coloured by sentiment label."""
    color = SENTIMENT_TAG_COLORS.get(str(label).lower(), INK_MUTED)
    return (
        f'<span class="ms-tag" style="background:{color};color:#0d0d0d">'
        f"{str(label).upper()}</span>"
    )


def headline_card(row: pd.Series) -> str:
    """Render one message as an HTML card."""
    label = row.get("vader_label", "neutral")
    score = row.get("compound", 0.0)
    date = row.get("session_date")
    date_text = pd.Timestamp(date).date() if pd.notna(date) else ""
    # Show the message as the sentiment engines see it: link shorteners and
    # @-handles are stripped, since they carry no sentiment and only add noise.
    text = clean_text(str(row.get("text", "")))
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<div class="ms-card"><div class="txt">{text}</div>'
        f'<div class="meta">{sentiment_tag(label)} score {score:+.3f} · '
        f'{row.get("ticker", "")} · session {date_text}</div></div>'
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def sidebar() -> dict:
    """Render the sidebar and return the user's selections."""
    st.sidebar.markdown("## MarketSense AI")
    st.sidebar.caption("Financial news sentiment & stock reaction prediction")

    page = st.sidebar.radio(
        "Page",
        [
            "Market News Overview",
            "Sentiment Analytics",
            "News to Market Reaction",
            "ML Lab",
            "Headline Analyzer",
            "Methodology",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.caption(DISCLAIMER)
    return {"page": page}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_news_overview(news: pd.DataFrame, headlines: pd.DataFrame, metadata: dict) -> None:
    """Latest headlines, filters, sentiment mix and news volume."""
    st.markdown(
        '<div class="ms-hero"><h1>Market news overview</h1>'
        "<p>What was published about each company, how it was scored, and which "
        "trading session it was attributed to.</p></div>",
        unsafe_allow_html=True,
    )

    metric_row([
        ("Messages analysed", f"{metadata.get('messages_ingested', 0):,}",
         "Individual financial messages scored by the sentiment engines"),
        ("Ticker-sessions", f"{metadata.get('ticker_sessions_with_news', 0):,}",
         "Company-days with enough coverage to aggregate"),
        ("Companies", f"{metadata.get('tickers_with_news', 0)}", None),
        ("Published after the close", f"{metadata.get('share_published_after_close', 0) * 100:.1f}%",
         "These are attributed to the next trading session, not the current one"),
    ])

    st.markdown(
        f'<div class="ms-note"><b>Timestamp alignment.</b> '
        f"{metadata.get('share_published_after_close', 0) * 100:.1f}% of messages were "
        f"published at or after the New York close. They cannot have moved that day's "
        f"closing price, so they are rolled forward to the next trading session before "
        f"anything is aggregated. Skipping this step is the most common way a "
        f"news-and-markets study leaks future information.</div>",
        unsafe_allow_html=True,
    )

    tickers = sorted(headlines["ticker"].dropna().unique().tolist())
    columns = st.columns([2, 2, 3])
    with columns[0]:
        chosen = st.multiselect("Companies", tickers, default=tickers[:4] if tickers else [])
    with columns[1]:
        labels = ["positive", "neutral", "negative"]
        chosen_labels = st.multiselect("Sentiment", labels, default=labels)
    with columns[2]:
        search = st.text_input("Search text", placeholder="e.g. earnings, upgrade, revenue")

    filtered = headlines.copy()
    if chosen:
        filtered = filtered.loc[filtered["ticker"].isin(chosen)]
    if chosen_labels and "vader_label" in filtered.columns:
        filtered = filtered.loc[filtered["vader_label"].isin(chosen_labels)]
    if search:
        filtered = filtered.loc[filtered["text"].str.contains(search, case=False, na=False)]

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Messages ({len(filtered):,} matching)")
        if filtered.empty:
            st.info("No messages match these filters.")
        else:
            for _, row in filtered.head(25).iterrows():
                st.markdown(headline_card(row), unsafe_allow_html=True)
    with right:
        if not filtered.empty and "vader_label" in filtered.columns:
            st.plotly_chart(charts.sentiment_distribution(filtered), use_container_width=True)
        subset = news.loc[news["ticker"].isin(chosen)] if chosen else news
        if not subset.empty:
            st.plotly_chart(charts.news_volume_chart(subset), use_container_width=True)

    with st.expander("Fetch current headlines (requires network access)"):
        st.caption(
            "The bundled corpus is historical. This optional lookup pulls current "
            "headlines through yfinance and scores them with the same engines. "
            "Nothing in the published results depends on it."
        )
        live_ticker = st.text_input("Ticker for live lookup", value="AAPL").strip().upper()
        if st.button("Fetch live headlines"):
            with st.spinner("Contacting news source..."):
                live = fetch_live_headlines(live_ticker)
            if live.empty:
                st.info(
                    "No live headlines available — the network may be unreachable "
                    "from this environment. The rest of the app is unaffected."
                )
            else:
                engine = cached_engines()["VADER (general purpose)"]
                scored = engine.score_batch(live["headline"].tolist())
                live["sentiment"] = scored["label"].to_numpy()
                live["score"] = scored["compound"].to_numpy()
                st.dataframe(
                    live[["headline", "publisher", "sentiment", "score"]],
                    use_container_width=True, hide_index=True,
                )


def page_sentiment_analytics(news: pd.DataFrame) -> None:
    """Sentiment through time, distribution, and company rankings."""
    st.markdown(
        '<div class="ms-hero"><h1>Sentiment analytics</h1>'
        "<p>How coverage tone moves through time and how it differs across "
        "companies.</p></div>",
        unsafe_allow_html=True,
    )

    tickers = sorted(news["ticker"].unique().tolist())
    selection = st.selectbox("Company", ["All companies"] + tickers)
    subset = news if selection == "All companies" else news.loc[news["ticker"] == selection]

    mean_sentiment = float(subset["mean_sentiment"].mean())
    positive_days = float((subset["mean_sentiment"] > 0).mean())
    metric_row([
        ("Ticker-sessions", f"{len(subset):,}", None),
        ("Average sentiment", f"{mean_sentiment:+.4f}",
         "Mean of the daily average sentiment score, on a -1 to +1 scale"),
        ("Sessions with net-positive tone", f"{positive_days * 100:.1f}%", None),
        ("Messages per session", f"{subset['headline_count'].mean():.1f}", None),
    ])

    st.markdown(
        '<div class="ms-note">Financial news carries a well-documented positive skew: '
        "companies publicise good results more readily than bad ones, and much routine "
        "coverage is neutral-to-favourable. A positive average is therefore expected and "
        "is not evidence of a bullish market.</div>",
        unsafe_allow_html=True,
    )

    st.plotly_chart(
        charts.sentiment_over_time(subset, None if selection == "All companies" else selection),
        use_container_width=True,
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.news_volume_chart(subset), use_container_width=True)
    with right:
        histogram = subset["mean_sentiment"].dropna()
        import plotly.graph_objects as go

        from src.visualization.theme import apply_theme, series_color

        figure = go.Figure(
            go.Histogram(
                x=histogram, nbinsx=60,
                marker={"color": series_color(0), "line": {"width": 0}},
                hovertemplate="%{x:.3f}: %{y} sessions<extra></extra>",
            )
        )
        figure = apply_theme(
            figure, title="Distribution of daily mean sentiment",
            x_title="Mean sentiment", y_title="Ticker-sessions", height=340, showlegend=False,
        )
        figure.update_layout(hovermode="closest")
        st.plotly_chart(figure, use_container_width=True)

    st.subheader("Company rankings")
    ranking = ticker_sentiment_ranking(news)
    st.plotly_chart(charts.ticker_sentiment_chart(ranking), use_container_width=True)

    columns = st.columns(2)
    with columns[0]:
        st.markdown("**Most positively covered**")
        st.dataframe(
            ranking.head(10)[["ticker", "avg_sentiment", "sessions", "total_headlines"]]
            .style.format({"avg_sentiment": "{:+.4f}"}),
            use_container_width=True, hide_index=True,
        )
    with columns[1]:
        st.markdown("**Least positively covered**")
        st.dataframe(
            ranking.tail(10).iloc[::-1][["ticker", "avg_sentiment", "sessions", "total_headlines"]]
            .style.format({"avg_sentiment": "{:+.4f}"}),
            use_container_width=True, hide_index=True,
        )


def page_reaction(frame: pd.DataFrame) -> None:
    """The central research question: what happens after the news?"""
    st.markdown(
        '<div class="ms-hero"><h1>News to market reaction</h1>'
        "<p>Does the tone of a day's coverage tell you anything about what the "
        "stock does next?</p></div>",
        unsafe_allow_html=True,
    )

    comparison = contemporaneous_vs_forward(frame)
    same_day = comparison.loc[comparison["column"] == "same_day_return"]
    next_day = comparison.loc[comparison["column"] == "forward_return_1d"]

    if not same_day.empty and not next_day.empty:
        same_r = float(same_day.iloc[0]["pearson_r"])
        next_r = float(next_day.iloc[0]["pearson_r"])
        same_p = float(same_day.iloc[0]["pearson_p"])
        next_p = float(next_day.iloc[0]["pearson_p"])
        st.markdown(
            f'<div class="ms-find"><b>The central finding.</b> Daily news sentiment '
            f"correlates <b>{same_r:+.4f}</b> with the <i>same session's</i> return "
            f"(p = {same_p:.2g}) but only <b>{next_r:+.4f}</b> with the <i>next</i> "
            f"session's return (p = {next_p:.2g}). The information in the news is "
            f"already reflected in the price by the closing bell. That is what market "
            f"efficiency predicts, and it is the honest answer to whether headline "
            f"sentiment can be used to forecast tomorrow.</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Contemporaneous versus predictive association")
    st.dataframe(
        comparison[["window", "pearson_r", "pearson_p", "observations", "significant_at_5pct"]]
        .style.format({"pearson_r": "{:+.4f}", "pearson_p": "{:.3g}", "observations": "{:,}"}),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Returns by sentiment bucket")
    st.markdown(
        f'<div class="ms-note">Sessions are bucketed as Positive when the average '
        f"sentiment is at or above {STRONG_POSITIVE_THRESHOLD:+.2f}, Negative at or below "
        f"{STRONG_NEGATIVE_THRESHOLD:+.2f}, and Neutral in between.</div>",
        unsafe_allow_html=True,
    )

    table = returns_by_sentiment(frame)
    horizon = st.radio(
        "Forward horizon", ["1 session", "2 sessions", "5 sessions"],
        horizontal=True, label_visibility="collapsed",
    )
    column = {
        "1 session": "forward_return_1d_mean",
        "2 sessions": "forward_return_2d_mean",
        "5 sessions": "forward_return_5d_mean",
    }[horizon]
    st.plotly_chart(charts.returns_by_sentiment_chart(table, column), use_container_width=True)

    display = table.copy()
    numeric = [c for c in display.columns if c.startswith("forward_return")]
    st.dataframe(
        display[["bucket", "observations"] + numeric]
        .style.format({c: "{:+.4f}" for c in numeric} | {"observations": "{:,}"}),
        use_container_width=True, hide_index=True,
    )

    spread = sentiment_spread_test(frame)
    if spread.get("status") == "ok":
        verdict = (
            "statistically significant at the 5% level"
            if spread["significant_at_5pct"]
            else "not statistically significant at the 5% level"
        )
        css = "ms-find" if spread["significant_at_5pct"] else "ms-warn"
        st.markdown(
            f'<div class="{css}"><b>Positive minus negative spread:</b> '
            f"{spread['spread_pct']:+.4f}% on the next session "
            f"({spread['n_positive']:,} positive-news days versus "
            f"{spread['n_negative']:,} negative-news days). Welch "
            f"t = {spread['t_statistic']:.3f}, p = {spread['p_value']:.4f} — {verdict}.</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Event study")
    st.plotly_chart(charts.event_study_chart(event_study(frame)), use_container_width=True)

    st.subheader("Scatter view")
    columns = st.columns(2)
    with columns[0]:
        x_column = st.selectbox(
            "Sentiment measure",
            [c for c in ("mean_sentiment", "net_sentiment", "model_mean_sentiment",
                         "lexicon_mean_sentiment", "headline_count") if c in frame.columns],
        )
    with columns[1]:
        y_column = st.selectbox(
            "Return",
            [c for c in ("same_day_return", "forward_return_1d", "forward_return_2d",
                         "forward_return_5d") if c in frame.columns],
            index=1,
        )
    st.plotly_chart(charts.sentiment_scatter(frame, x_column, y_column),
                    use_container_width=True)

    st.subheader("Correlation of each sentiment measure with the next-session return")
    correlations = sentiment_return_correlation(frame)
    st.dataframe(
        correlations.style.format(
            {"pearson_r": "{:+.4f}", "pearson_p": "{:.3g}",
             "spearman_rho": "{:+.4f}", "spearman_p": "{:.3g}", "observations": "{:,}"}
        ),
        use_container_width=True, hide_index=True,
    )

    volume = news_volume_vs_volatility(frame)
    if volume.get("status") == "ok":
        st.markdown(
            f'<div class="ms-note"><b>News volume and volatility.</b> Abnormal news '
            f"volume correlates {volume['pearson_r']:+.4f} with 20-day realised "
            f"volatility (p = {volume['pearson_p']:.3g}, n = {volume['observations']:,}). "
            f"Coverage intensity tracks how turbulent a stock has been, which is a "
            f"relationship about attention rather than about direction.</div>",
            unsafe_allow_html=True,
        )


def page_ml_lab(experiment_report: dict) -> None:
    """The controlled experiment: market-only versus market plus sentiment."""
    st.markdown(
        '<div class="ms-hero"><h1>ML lab</h1>'
        "<p>Two models on identical rows with an identical split. The only "
        "difference is whether the news features are included.</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ms-note"><b>Why this design.</b> Training one classifier on '
        "everything tells you nothing about where its performance came from. Training "
        "the same model twice — once with market features only, once with market plus "
        "sentiment — on exactly the same rows makes the difference in ROC-AUC "
        "attributable to the news layer. A paired bootstrap over the test rows then "
        "says whether that difference is distinguishable from noise.</div>",
        unsafe_allow_html=True,
    )

    from src.models.registry import available_models

    specs = available_models()
    columns = st.columns([2, 1, 1])
    with columns[0]:
        model_keys = st.multiselect(
            "Models", list(specs),
            default=[k for k in ("logistic_regression", "random_forest", "gradient_boosting")
                     if k in specs],
            format_func=lambda key: specs[key].display_name,
        )
    with columns[1]:
        horizon = st.selectbox("Forward horizon (sessions)", [1, 2, 5], index=0)
    with columns[2]:
        bootstrap = st.selectbox("Bootstrap resamples", [0, 500, 2000], index=1)

    if not model_keys:
        st.warning("Select at least one model.")
        return

    dataset, result = cached_experiment(horizon, tuple(model_keys), bootstrap)

    metric_row([
        ("Observations", f"{result.dataset_rows:,}", None),
        ("Companies", f"{result.n_tickers}", None),
        ("Market features", f"{len(dataset.market_features)}", None),
        ("Sentiment features", f"{len(dataset.sentiment_features)}", None),
    ])
    metric_row([
        ("Train", f"{result.split.bounds['train'][0]} → {result.split.bounds['train'][1]}",
         f"{result.split.sizes['train']:,} rows"),
        ("Validation", f"{result.split.bounds['validation'][0]} → {result.split.bounds['validation'][1]}",
         f"{result.split.sizes['validation']:,} rows"),
        ("Test", f"{result.split.bounds['test'][0]} → {result.split.bounds['test'][1]}",
         f"{result.split.sizes['test']:,} rows"),
        ("Up-day share in test", f"{result.split.y_test.mean():.4f}", None),
    ])

    st.subheader("Results")
    table = result.table()
    st.dataframe(
        table.drop(columns=["group_key", "model_key"]).style.format(
            {c: "{:.4f}" for c in table.columns if table[c].dtype.kind == "f"}, na_rep="-"
        ),
        use_container_width=True, hide_index=True,
    )
    st.plotly_chart(charts.group_comparison_chart(table), use_container_width=True)

    if result.comparisons:
        st.subheader("Does sentiment help?")
        st.plotly_chart(charts.bootstrap_chart(result.comparisons), use_container_width=True)

        improved = [c for c in result.comparisons.values() if c["observed_difference"] > 0]
        significant = [
            c for c in result.comparisons.values()
            if not np.isnan(c.get("ci_lower_2.5pct", np.nan))
            and c["ci_lower_2.5pct"] > 0
        ]
        if significant:
            verdict = (
                f"Adding news sentiment improved test ROC-AUC for "
                f"{len(significant)} of {len(result.comparisons)} models by a margin "
                f"whose 95% confidence interval excludes zero."
            )
            css = "ms-find"
        elif improved:
            verdict = (
                f"News sentiment nudged ROC-AUC up for {len(improved)} of "
                f"{len(result.comparisons)} models, but every confidence interval "
                f"includes zero. The effect is not distinguishable from noise."
            )
            css = "ms-warn"
        else:
            verdict = (
                "Adding news sentiment did not improve any model on this test window. "
                "For the tree ensembles it slightly reduced ROC-AUC, which is what "
                "happens when extra features add variance without adding signal. This "
                "is a legitimate research finding and is reported as measured."
            )
            css = "ms-warn"
        st.markdown(f'<div class="{css}"><b>Verdict.</b> {verdict}</div>',
                    unsafe_allow_html=True)

        detail = pd.DataFrame(
            [
                {
                    "Model": c["model_name"],
                    "Market only": c["market_only_auc"],
                    "Market + sentiment": c["market_plus_sentiment_auc"],
                    "Difference": c["observed_difference"],
                    "CI lower": c.get("ci_lower_2.5pct"),
                    "CI upper": c.get("ci_upper_97.5pct"),
                }
                for c in result.comparisons.values()
            ]
        )
        st.dataframe(
            detail.style.format(
                {c: "{:+.4f}" if c in ("Difference", "CI lower", "CI upper") else "{:.4f}"
                 for c in detail.columns if detail[c].dtype.kind == "f"},
                na_rep="-",
            ),
            use_container_width=True, hide_index=True,
        )

    st.subheader("ROC curves and confusion matrices")
    left, right = st.columns([3, 2])
    with left:
        curves = {}
        for group, models in result.results.items():
            best = result.best_in_group(group)
            fpr, tpr = roc_points(result.split.y_test, best.test_probabilities)
            curves[f"{GROUP_LABELS[group]} ({best.model_name})"] = (
                fpr, tpr, best.test_metrics.roc_auc
            )
        st.plotly_chart(charts.roc_curve_chart(curves), use_container_width=True)
    with right:
        group_choice = st.selectbox(
            "Confusion matrix for", list(result.results),
            format_func=lambda key: GROUP_LABELS[key],
        )
        best = result.best_in_group(group_choice)
        st.plotly_chart(charts.confusion_chart(best.confusion_matrix), use_container_width=True)
        st.caption(f"{best.model_name}, {GROUP_LABELS[group_choice]}, test window.")

    st.subheader("Where do the sentiment features rank?")
    enriched = result.best_in_group("market_plus_sentiment")
    importance, method = top_features(
        enriched.pipeline, enriched.feature_names,
        features=result.split.X_test[enriched.feature_names],
        target=result.split.y_test, top_n=20,
    )
    importance["is_sentiment"] = importance["feature"].isin(set(dataset.sentiment_features))
    shares = group_importance_share(importance, dataset.sentiment_features)

    st.markdown(
        f'<div class="ms-note">In the top 20 features of the best combined model, the '
        f"sentiment block accounts for <b>{shares['sentiment'] * 100:.1f}%</b> of total "
        f"importance and <b>{int(importance.head(10)['is_sentiment'].sum())}</b> of the "
        f"top 10 slots. Importance ({method}) says which features the model used, not "
        f"that using them improved out-of-sample performance.</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        charts.feature_importance_chart(
            importance, title=f"Top 20 features - {enriched.model_name} ({method})",
            highlight_column="is_sentiment",
        ),
        use_container_width=True,
    )

    if result.warnings:
        st.caption("Warnings: " + "; ".join(result.warnings))


def page_analyzer(sentiment_report: dict) -> None:
    """Score arbitrary text with every available engine."""
    st.markdown(
        '<div class="ms-hero"><h1>Headline analyzer</h1>'
        "<p>Run any piece of financial text through all three sentiment engines "
        "and compare what they say.</p></div>",
        unsafe_allow_html=True,
    )

    examples = [
        "Apple announces record quarterly revenue, beating analyst expectations",
        "Company warns of significant losses and cuts full-year guidance",
        "Board appoints new chief financial officer effective next month",
        "Shares tumble after regulator opens investigation into accounting practices",
        "Firm raises dividend and announces a $10 billion buyback programme",
    ]
    example = st.selectbox("Start from an example", ["(write my own)"] + examples)
    default = "" if example == "(write my own)" else example
    text = st.text_area("Financial headline or sentence", value=default, height=100,
                        placeholder="Type or paste a headline...")

    if not text.strip():
        st.info("Enter some text to analyse.")
    else:
        engines = cached_engines()
        rows = []
        for name, engine in engines.items():
            score = engine.score(text)
            rows.append(
                {
                    "Engine": name,
                    "Label": score.label,
                    "Score": score.compound,
                    "Confidence": score.confidence,
                    "Positive": score.positive,
                    "Neutral": score.neutral,
                    "Negative": score.negative,
                }
            )
        table = pd.DataFrame(rows)

        primary_name = "Trained finance classifier (PhraseBank)"
        primary = (
            table.loc[table["Engine"] == primary_name].iloc[0]
            if primary_name in table["Engine"].values
            else table.iloc[0]
        )

        columns = st.columns([2, 3])
        with columns[0]:
            st.plotly_chart(charts.sentiment_gauge(float(primary["Score"])),
                            use_container_width=True)
            st.markdown(
                f"<div style='text-align:center'>{sentiment_tag(primary['Label'])}"
                f"<span style='color:#898781;font-size:.8rem'> · "
                f"{primary['Engine']}</span></div>",
                unsafe_allow_html=True,
            )
        with columns[1]:
            st.dataframe(
                table.style.format(
                    {c: "{:+.3f}" if c == "Score" else "{:.3f}"
                     for c in ("Score", "Confidence", "Positive", "Neutral", "Negative")}
                ),
                use_container_width=True, hide_index=True,
            )
            agreement = table["Label"].nunique() == 1
            if agreement:
                st.markdown(
                    f'<div class="ms-note">All engines agree: <b>{primary["Label"]}</b>.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="ms-warn">The engines disagree. This usually means the '
                    "text contains finance-specific vocabulary that a general-purpose "
                    "lexicon reads differently — words like <i>liability</i>, "
                    "<i>crude</i> or <i>charge</i> are negative in everyday English but "
                    "routine in a financial context.</div>",
                    unsafe_allow_html=True,
                )

        st.markdown(
            '<div class="ms-warn"><b>This is a sentiment reading, not a price '
            f"forecast.</b> The analysis on the reaction page shows that headline tone "
            f"tracks the same session's move but carries little information about the "
            f"next one. {DISCLAIMER}</div>",
            unsafe_allow_html=True,
        )

    benchmark = sentiment_report.get("engine_benchmark", {})
    if benchmark:
        st.subheader("How accurate are these engines?")
        corpus = sentiment_report.get("corpus", {})
        st.markdown(
            f'<div class="ms-note">Measured on {corpus.get("n_sentences", 0):,} sentences '
            f"from the <b>Financial PhraseBank</b>, a corpus of financial news sentences "
            f"labelled by annotators with a finance background. Each engine scores the "
            f"same held-out sentences, so the comparison is like-for-like.</div>",
            unsafe_allow_html=True,
        )
        rows = [
            {
                "Engine": stats["display_name"],
                "Accuracy": stats["accuracy"],
                "Macro F1": stats["macro_f1"],
                "Weighted F1": stats["weighted_f1"],
            }
            for stats in benchmark.values()
        ]
        frame = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
        st.dataframe(
            frame.style.format({c: "{:.4f}" for c in ("Accuracy", "Macro F1", "Weighted F1")}),
            use_container_width=True, hide_index=True,
        )
        st.caption(corpus.get("citation", ""))


def page_methodology(metadata: dict, sentiment_report: dict) -> None:
    """Data, NLP method, alignment, ML design, limitations and disclaimer."""
    st.markdown(
        '<div class="ms-hero"><h1>Methodology</h1>'
        "<p>Where the data comes from, how sentiment is measured, how news is "
        "matched to trading sessions, and what this project does not claim.</p></div>",
        unsafe_allow_html=True,
    )

    st.subheader("Research question")
    st.markdown(
        """
**Can financial news sentiment provide useful information about short-term stock
price direction?**

Supporting questions: which companies receive the most positive and negative
coverage; whether strongly negative coverage corresponds with worse subsequent
returns; whether sentiment adds predictive information *beyond* what price and
volume features already provide; and how the market reaction differs across
positive, neutral and negative coverage.
        """
    )

    st.subheader("Data")
    if metadata:
        st.markdown(
            f"""
- **Corpus:** {metadata.get('source_name', 'n/a')}
- **Messages ingested:** {metadata.get('messages_ingested', 0):,}
- **Aligned to trading sessions:** {metadata.get('messages_aligned', 0):,}
- **Published after the close:** {metadata.get('share_published_after_close', 0) * 100:.1f}%
- **Ticker-sessions retained** (at least
  {metadata.get('min_messages_per_session', 3)} messages):
  {metadata.get('ticker_sessions_with_news', 0):,} across
  {metadata.get('tickers_with_news', 0)} companies
- **News window:** {metadata.get('news_start_date')} to {metadata.get('news_end_date')}
- **Price window:** {metadata.get('price_start_date')} to {metadata.get('price_end_date')}
            """
        )
        st.caption(f"Source: {metadata.get('source_url', 'n/a')}")
        st.markdown(
            f'<div class="ms-note">{metadata.get("redistribution_note", "")}</div>',
            unsafe_allow_html=True,
        )

    st.subheader("Sentiment methodology")
    st.markdown(
        """
Three engines, chosen to be complementary:

1. **VADER** — a general-purpose, social-media-tuned rule-based scorer. Fast and
   dependency-light, and the natural baseline because it has no finance
   vocabulary at all.
2. **Loughran-McDonald** — the finance sentiment word lists built by reading
   corporate filings and reclassifying words that general dictionaries get wrong
   in a financial context. *Liability*, *crude*, *charge* and *tax* are negative
   in everyday English and routine in finance.
3. **Trained classifier** — TF-IDF over unigrams and bigrams feeding a logistic
   regression, fitted on the Financial PhraseBank. This is the only engine that
   *learns* from finance-specific labelled data, so it can pick up multi-word
   cues such as "below expectations" or "raised guidance".

**FinBERT** is supported as an optional fourth engine. It is not enabled by
default: the model weights are several hundred megabytes, which is impractical
on free application hosting, so the deployed demo uses the three lightweight
engines and loses no functionality.
        """
    )

    benchmark = sentiment_report.get("engine_benchmark", {})
    if benchmark:
        corpus = sentiment_report.get("corpus", {})
        rows = [
            {
                "Engine": stats["display_name"],
                "Accuracy": stats["accuracy"],
                "Macro F1": stats["macro_f1"],
            }
            for stats in benchmark.values()
        ]
        frame = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
        st.markdown(
            f"Measured on held-out sentences from the Financial PhraseBank "
            f"({corpus.get('n_sentences', 0):,} labelled sentences in total):"
        )
        st.dataframe(
            frame.style.format({"Accuracy": "{:.4f}", "Macro F1": "{:.4f}"}),
            use_container_width=True, hide_index=True,
        )

    st.subheader("Aligning news with trading sessions")
    st.markdown(
        f"""
This is where a news-and-markets study most often leaks future information. A
headline published at 21:30 UTC lands *after* the New York close, so it cannot
have moved that day's closing price. Attributing it to that day and then
predicting the same day's close-to-close return would hand the model the answer.

The rule applied to every message:

1. convert the publication timestamp from UTC to `America/New_York`;
2. if it is at or after 16:00 local, roll to the next calendar day;
3. roll forward over weekends and market holidays until a real trading session
   is reached, using the exchange calendar implied by the price data.

**{metadata.get('share_published_after_close', 0) * 100:.1f}%** of the corpus fell
after the close and was rolled forward.
        """
    )

    st.subheader("Machine learning design")
    st.markdown(
        """
Three feature groups are trained on **identical rows** with an **identical
chronological split** and identical hyper-parameters:

| Group | Contents |
|---|---|
| Market only | price, momentum, volatility, volume, moving-average ratios, RSI, MACD, Bollinger position, broad-market context |
| Market + sentiment | the above plus the daily news aggregates |
| Sentiment only | the news aggregates alone, as a diagnostic |

Because the only difference is the sentiment block, the change in ROC-AUC is
attributable to the news layer. A paired bootstrap over the test rows — resampling
rows rather than models, so the pairing is preserved — gives a confidence
interval for the difference itself, which is what turns "0.53 versus 0.54" into
a statement about whether the gap is distinguishable from noise.

The split is cut on **calendar dates**, not row positions, so a single trading
session can never appear in two partitions. The corpus spans roughly two years,
so a 60/20/20 cut is used rather than 70/15/15: it trades some training data for
a materially more reliable held-out estimate.
        """
    )

    st.subheader("Limitations")
    st.markdown(
        """
- The corpus spans roughly two years of one market regime and covers large-cap
  US names with heavy coverage. Neither the sentiment distribution nor the
  reaction pattern should be extrapolated beyond that.
- Message text is short and informal. Cashtag-tagged posts are noisier than
  curated newswire copy, and a meaningful fraction is automated or promotional.
- Daily aggregation discards intraday timing. A headline at 09:35 and one at
  15:55 are treated identically, even though the first has almost a full session
  to be priced in.
- Sentiment is measured on text alone. There is no entity resolution, no
  distinction between a company being the subject of a story and merely being
  mentioned, and no weighting by publisher reach.
- The prediction target is direction, not magnitude. A model can be right about
  direction and wrong about everything that matters economically.
- No transaction costs, liquidity constraints or capacity limits are modelled,
  because no trading strategy is proposed.
        """
    )

    st.subheader("Tech stack")
    st.markdown(
        "Python 3.11 · pandas · NumPy · scikit-learn · XGBoost · SciPy · VADER · "
        "pysentiment2 (Loughran-McDonald) · Plotly · Streamlit · yfinance · "
        "joblib · pytest · optional FinBERT via transformers"
    )

    st.divider()
    st.markdown(f"**Disclaimer.** {DISCLAIMER}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the selected page."""
    selections = sidebar()
    page = selections["page"]

    try:
        news = cached_news()
        headlines = cached_headlines()
        metadata = cached_metadata()
    except SnapshotMissingError as exc:
        st.error("The bundled dataset is missing from this checkout.")
        st.caption(str(exc))
        st.info(
            "Rebuild it with `python scripts/build_dataset.py` after downloading "
            "the source corpus described in the README."
        )
        return

    _, sentiment_report = cached_reports()

    if page == "Market News Overview":
        page_news_overview(news, headlines, metadata)
    elif page == "Sentiment Analytics":
        page_sentiment_analytics(news)
    elif page == "News to Market Reaction":
        frame, _, _, _ = cached_dataset_frame(1)
        page_reaction(frame)
    elif page == "ML Lab":
        experiment_report, _ = cached_reports()
        page_ml_lab(experiment_report)
    elif page == "Headline Analyzer":
        page_analyzer(sentiment_report)
    elif page == "Methodology":
        page_methodology(metadata, sentiment_report)


if __name__ == "__main__":
    main()
