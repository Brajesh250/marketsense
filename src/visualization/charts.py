"""Plotly chart builders for the MarketSense AI dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.visualization.theme import (
    DIVERGING,
    DOWN_COLOR,
    INK_MUTED,
    INK_SECONDARY,
    SEQUENTIAL_BLUE,
    STATUS_WARNING,
    UP_COLOR,
    apply_theme,
    series_color,
)

SENTIMENT_COLORS: dict[str, str] = {
    "Positive": UP_COLOR,
    "positive": UP_COLOR,
    "Neutral": STATUS_WARNING,
    "neutral": STATUS_WARNING,
    "Negative": DOWN_COLOR,
    "negative": DOWN_COLOR,
}


def _sentiment_palette(labels) -> list[str]:
    """Map sentiment labels onto the reserved status colours."""
    return [SENTIMENT_COLORS.get(str(label), INK_MUTED) for label in labels]


def _add_headroom(figure: go.Figure, values, pad: float = 0.14) -> go.Figure:
    """Extend the y-axis so labels drawn outside the bars are not clipped."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return figure
    low = float(min(array.min(), 0.0))
    high = float(max(array.max(), 0.0))
    span = high - low or (abs(high) or 1.0)
    figure.update_yaxes(range=[low - span * pad * 0.5, high + span * pad])
    return figure


def sentiment_distribution(frame: pd.DataFrame, label_column: str = "vader_label") -> go.Figure:
    """Counts of each sentiment label, printed on the bars."""
    counts = frame[label_column].value_counts()
    order = [label for label in ("positive", "neutral", "negative") if label in counts.index]
    counts = counts.reindex(order)

    figure = go.Figure(
        go.Bar(
            x=[label.capitalize() for label in counts.index],
            y=counts.to_numpy(),
            marker={"color": _sentiment_palette(counts.index), "line": {"width": 0}},
            text=[f"{value:,}" for value in counts.to_numpy()],
            textposition="outside",
            textfont={"color": INK_SECONDARY, "size": 12},
            hovertemplate="%{x}: %{y:,} messages<extra></extra>",
        )
    )
    figure = apply_theme(figure, title="Sentiment distribution", y_title="Messages",
                         height=320, showlegend=False)
    figure.update_layout(hovermode="closest")
    return _add_headroom(figure, counts.to_numpy())


def sentiment_over_time(frame: pd.DataFrame, ticker: str | None = None) -> go.Figure:
    """Daily mean sentiment through time, with a 10-session average."""
    daily = frame.groupby("session_date")["mean_sentiment"].mean().sort_index()
    smoothed = daily.rolling(10, min_periods=3).mean()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=daily.index, y=daily, name="Daily mean", mode="lines",
            line={"color": series_color(0), "width": 1.2},
            hovertemplate="%{y:.3f}<extra>daily</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=smoothed.index, y=smoothed, name="10-session average", mode="lines",
            line={"color": series_color(1), "width": 2.4},
            hovertemplate="%{y:.3f}<extra>10-session</extra>",
        )
    )
    figure.add_hline(y=0, line={"color": INK_MUTED, "width": 1, "dash": "dot"})
    title = f"News sentiment over time - {ticker}" if ticker else "News sentiment over time"
    return apply_theme(figure, title=title, y_title="Mean sentiment", height=340)


def news_volume_chart(frame: pd.DataFrame) -> go.Figure:
    """Daily message counts split into positive, neutral and negative."""
    grouped = frame.groupby("session_date")[
        ["positive_headline_count", "neutral_headline_count", "negative_headline_count"]
    ].sum().sort_index()

    figure = go.Figure()
    for column, label in (
        ("positive_headline_count", "Positive"),
        ("neutral_headline_count", "Neutral"),
        ("negative_headline_count", "Negative"),
    ):
        figure.add_trace(
            go.Bar(
                x=grouped.index, y=grouped[column], name=label,
                marker={"color": SENTIMENT_COLORS[label],
                        "line": {"width": 0.6, "color": "rgba(26,26,25,1)"}},
                hovertemplate="%{y:,}<extra>" + label + "</extra>",
            )
        )
    figure = apply_theme(figure, title="Daily message volume by sentiment",
                         y_title="Messages", height=340)
    figure.update_layout(barmode="stack")
    return figure


def ticker_sentiment_chart(ranking: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Most positively and most negatively covered tickers."""
    head = ranking.head(top_n)
    tail = ranking.tail(top_n)
    combined = pd.concat([tail, head]).drop_duplicates(subset="ticker")
    combined = combined.sort_values("avg_sentiment")

    colors = [UP_COLOR if value >= 0 else DOWN_COLOR for value in combined["avg_sentiment"]]
    figure = go.Figure(
        go.Bar(
            x=combined["avg_sentiment"], y=combined["ticker"], orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            customdata=np.stack(
                [combined["sessions"], combined["total_headlines"]], axis=-1
            ),
            hovertemplate=(
                "%{y}: %{x:.3f}<br>%{customdata[0]:,} sessions, "
                "%{customdata[1]:,} messages<extra></extra>"
            ),
        )
    )
    figure = apply_theme(
        figure, title=f"Most and least positively covered tickers (top {top_n} each)",
        x_title="Average daily sentiment", height=max(360, 22 * len(combined) + 110),
        showlegend=False,
    )
    figure.update_layout(hovermode="closest", margin={"l": 70, "r": 30, "t": 74, "b": 44})
    return figure


def returns_by_sentiment_chart(
    table: pd.DataFrame, horizon_column: str = "forward_return_1d_mean"
) -> go.Figure:
    """Mean forward return within each sentiment bucket."""
    if horizon_column not in table.columns:
        horizon_column = [c for c in table.columns if c.endswith("_mean")][0]

    figure = go.Figure(
        go.Bar(
            x=table["bucket"], y=table[horizon_column],
            marker={"color": _sentiment_palette(table["bucket"]), "line": {"width": 0}},
            text=[f"{value:+.4f}%" for value in table[horizon_column]],
            textposition="outside",
            textfont={"color": INK_SECONDARY, "size": 11},
            customdata=table["observations"],
            hovertemplate="%{x}: %{y:+.4f}%<br>%{customdata:,} observations<extra></extra>",
        )
    )
    horizon = horizon_column.replace("forward_return_", "").replace("_mean", "")
    figure = apply_theme(
        figure, title=f"Mean {horizon} forward return by news sentiment",
        y_title="Mean return (%)", height=340, showlegend=False,
    )
    figure.add_hline(y=0, line={"color": INK_MUTED, "width": 1})
    figure.update_layout(hovermode="closest")
    return _add_headroom(figure, table[horizon_column].to_numpy(), pad=0.30)


def event_study_chart(table: pd.DataFrame) -> go.Figure:
    """Cumulative average return by horizon for each sentiment bucket."""
    figure = go.Figure()
    for bucket in ("Positive", "Neutral", "Negative"):
        subset = table.loc[table["bucket"] == bucket].sort_values("horizon")
        if subset.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=subset["horizon"], y=subset["mean_cumulative_return_pct"],
                name=f"{bucket} news", mode="lines+markers",
                line={"color": SENTIMENT_COLORS[bucket], "width": 2.4},
                marker={"size": 9, "line": {"color": "rgba(26,26,25,0.9)", "width": 1.5}},
                hovertemplate="Day +%{x}: %{y:+.4f}%<extra>" + bucket + "</extra>",
            )
        )
    figure.add_hline(y=0, line={"color": INK_MUTED, "width": 1, "dash": "dot"})
    return apply_theme(
        figure, title="Event study: cumulative average return after a news day",
        x_title="Trading sessions after the news day",
        y_title="Cumulative mean return (%)", height=380,
    )


def sentiment_scatter(
    frame: pd.DataFrame,
    x_column: str = "mean_sentiment",
    y_column: str = "forward_return_1d",
    max_points: int = 4000,
) -> go.Figure:
    """Scatter of daily sentiment against a return, with a fitted line."""
    aligned = frame[[x_column, y_column]].dropna()
    if len(aligned) > max_points:
        aligned = aligned.sample(max_points, random_state=42)

    x = aligned[x_column].to_numpy()
    y = aligned[y_column].to_numpy() * 100

    figure = go.Figure()
    figure.add_trace(
        go.Scattergl(
            x=x, y=y, mode="markers", name="Ticker-sessions",
            marker={"color": series_color(0), "size": 4, "opacity": 0.35},
            hovertemplate="sentiment %{x:.3f}, return %{y:+.2f}%<extra></extra>",
        )
    )
    if len(x) > 2:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 50)
        figure.add_trace(
            go.Scatter(
                x=line_x, y=slope * line_x + intercept, mode="lines",
                name=f"Fit (slope {slope:+.3f})",
                line={"color": series_color(1), "width": 2.4},
                hovertemplate="%{y:+.3f}%<extra>fit</extra>",
            )
        )
    figure = apply_theme(
        figure, title=f"{x_column.replace('_', ' ')} versus {y_column.replace('_', ' ')}",
        x_title=x_column.replace("_", " "), y_title="Return (%)", height=420,
    )
    figure.update_layout(hovermode="closest")
    return figure


def group_comparison_chart(table: pd.DataFrame, metric: str = "test_roc_auc") -> go.Figure:
    """Compare feature groups and models on one metric."""
    clean = table.dropna(subset=[metric]).copy()
    clean["label"] = clean["model"] + " · " + clean["feature_group"]
    clean = clean.sort_values(metric)

    palette = {
        "market_only": series_color(0),
        "market_plus_sentiment": series_color(2),
        "sentiment_only": series_color(3),
        "baseline": INK_MUTED,
    }
    colors = [palette.get(key, INK_MUTED) for key in clean["group_key"]]

    figure = go.Figure(
        go.Bar(
            x=clean[metric], y=clean["label"], orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{value:.4f}" for value in clean[metric]],
            textposition="outside",
            textfont={"color": INK_SECONDARY, "size": 11},
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    if metric.endswith("roc_auc"):
        figure.add_vline(
            x=0.5, line={"color": INK_MUTED, "width": 1, "dash": "dash"},
            annotation_text="No skill (0.50)", annotation_position="bottom right",
            annotation_font={"color": INK_MUTED, "size": 10},
        )
    figure = apply_theme(
        figure, title=f"Feature-group comparison - {metric.replace('_', ' ')}",
        x_title=metric.replace("_", " "), height=max(340, 30 * len(clean) + 110),
        showlegend=False,
    )
    figure.update_layout(hovermode="closest", margin={"l": 300, "r": 70, "t": 74, "b": 44})
    return figure


def roc_curve_chart(curves: dict[str, tuple[np.ndarray, np.ndarray, float | None]]) -> go.Figure:
    """Overlaid ROC curves with the no-skill diagonal."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], name="No skill (0.500)", mode="lines",
                   line={"color": INK_MUTED, "width": 1, "dash": "dash"}, hoverinfo="skip")
    )
    for i, (label, (fpr, tpr, auc)) in enumerate(curves.items()):
        suffix = f" ({auc:.3f})" if auc is not None else ""
        figure.add_trace(
            go.Scatter(
                x=fpr, y=tpr, name=f"{label}{suffix}", mode="lines",
                line={"color": series_color(i), "width": 2},
                hovertemplate="FPR %{x:.3f}, TPR %{y:.3f}<extra>" + label + "</extra>",
            )
        )
    figure = apply_theme(figure, title="ROC curves (test window)",
                         x_title="False positive rate", y_title="True positive rate",
                         height=420)
    figure.update_layout(hovermode="closest")
    return figure


def confusion_chart(matrix: np.ndarray, labels: tuple[str, str] = ("Down", "Up")) -> go.Figure:
    """Confusion matrix with counts printed in every cell."""
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=[f"Predicted {labels[0]}", f"Predicted {labels[1]}"],
            y=[f"Actual {labels[0]}", f"Actual {labels[1]}"],
            colorscale=SEQUENTIAL_BLUE, showscale=False,
            text=matrix, texttemplate="%{text:,}",
            textfont={"size": 18, "color": "#ffffff"},
            hovertemplate="%{y}, %{x}: %{z:,}<extra></extra>",
            xgap=3, ygap=3,
        )
    )
    figure = apply_theme(figure, title="Confusion matrix", height=320, showlegend=False)
    figure.update_layout(hovermode="closest")
    return figure


def feature_importance_chart(
    frame: pd.DataFrame, title: str = "Top predictive features", highlight_column: str | None = None
) -> go.Figure:
    """Horizontal bar chart of feature importances.

    When ``highlight_column`` is supplied, sentiment features are drawn in a
    second colour and labelled in the legend so the reader can see at a glance
    where the news block ranks.
    """
    ordered = frame.sort_values("importance")

    if highlight_column and highlight_column in ordered.columns:
        figure = go.Figure()
        for flag, label, color in (
            (False, "Market feature", series_color(0)),
            (True, "Sentiment feature", series_color(2)),
        ):
            subset = ordered.loc[ordered[highlight_column] == flag]
            if subset.empty:
                continue
            figure.add_trace(
                go.Bar(
                    x=subset["importance"], y=subset["feature"], orientation="h",
                    name=label, marker={"color": color, "line": {"width": 0}},
                    hovertemplate="%{y}: %{x:.5f}<extra>" + label + "</extra>",
                )
            )
        show_legend = True
    else:
        figure = go.Figure(
            go.Bar(
                x=ordered["importance"], y=ordered["feature"], orientation="h",
                marker={"color": series_color(0), "line": {"width": 0}},
                hovertemplate="%{y}: %{x:.5f}<extra></extra>",
            )
        )
        show_legend = False

    figure = apply_theme(
        figure, title=title, x_title="Importance",
        height=max(340, 24 * len(ordered) + 110), showlegend=show_legend,
    )
    figure.update_layout(hovermode="closest", margin={"l": 200, "r": 30,
                                                      "t": 74 if show_legend else 48, "b": 44},
                         barmode="overlay")
    figure.update_yaxes(tickfont={"size": 11, "color": INK_SECONDARY})
    return figure


def bootstrap_chart(comparisons: dict[str, dict]) -> go.Figure:
    """Sentiment effect on ROC-AUC with bootstrap confidence intervals."""
    rows = []
    for key, comparison in comparisons.items():
        if not isinstance(comparison, dict) or "observed_difference" not in comparison:
            continue
        rows.append(
            {
                "model": comparison.get("model_name", key),
                "difference": comparison["observed_difference"],
                "lower": comparison.get("ci_lower_2.5pct", float("nan")),
                "upper": comparison.get("ci_upper_97.5pct", float("nan")),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return apply_theme(go.Figure(), title="No comparison available", height=240)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=table["difference"], y=table["model"], mode="markers",
            name="Observed difference",
            marker={"color": series_color(0), "size": 12,
                    "line": {"color": "rgba(26,26,25,0.9)", "width": 1.5}},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": table["upper"] - table["difference"],
                "arrayminus": table["difference"] - table["lower"],
                "color": INK_MUTED,
                "thickness": 1.5,
                "width": 6,
            },
            hovertemplate="%{y}: %{x:+.4f}<extra></extra>",
        )
    )
    figure.add_vline(
        x=0, line={"color": INK_MUTED, "width": 1.5, "dash": "dash"},
        annotation_text="No effect", annotation_position="top right",
        annotation_font={"color": INK_MUTED, "size": 10},
    )
    figure = apply_theme(
        figure,
        title="Effect of adding news sentiment on test ROC-AUC (95% bootstrap CI)",
        x_title="Change in ROC-AUC", height=max(300, 46 * len(table) + 120),
        showlegend=False,
    )
    figure.update_layout(hovermode="closest", margin={"l": 190, "r": 40, "t": 74, "b": 44})
    return figure


def correlation_heatmap(matrix: pd.DataFrame, title: str = "Feature correlation") -> go.Figure:
    """Correlation matrix on a diverging scale."""
    figure = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(), x=list(matrix.columns), y=list(matrix.index),
            colorscale=DIVERGING, zmid=0, zmin=-1, zmax=1,
            colorbar={"tickfont": {"color": INK_MUTED, "size": 10}},
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>", xgap=1, ygap=1,
        )
    )
    figure = apply_theme(figure, title=title, height=560, showlegend=False)
    figure.update_layout(hovermode="closest", margin={"l": 150, "r": 24, "t": 48, "b": 150})
    figure.update_xaxes(tickangle=-45, tickfont={"size": 9, "color": INK_MUTED})
    figure.update_yaxes(tickfont={"size": 9, "color": INK_MUTED})
    return figure


def price_with_sentiment(prices: pd.DataFrame, news: pd.DataFrame, ticker: str) -> go.Figure:
    """Closing price with news days marked by sentiment bucket.

    Two measures on different scales must not share one chart with two y-axes,
    so sentiment is encoded as marker colour on the price line rather than as a
    second axis.
    """
    from src.evaluation.reaction import sentiment_bucket

    merged = prices.merge(news, on="session_date", how="left").sort_values("session_date")
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=merged["session_date"], y=merged["close"], name=f"{ticker} close",
            mode="lines", line={"color": series_color(0), "width": 1.8},
            hovertemplate="%{y:,.2f}<extra>close</extra>",
        )
    )
    with_news = merged.dropna(subset=["mean_sentiment"]).copy()
    if not with_news.empty:
        with_news["bucket"] = sentiment_bucket(with_news["mean_sentiment"])
        for bucket in ("Positive", "Negative"):
            subset = with_news.loc[with_news["bucket"] == bucket]
            if subset.empty:
                continue
            figure.add_trace(
                go.Scatter(
                    x=subset["session_date"], y=subset["close"],
                    name=f"{bucket} news day", mode="markers",
                    marker={"color": SENTIMENT_COLORS[bucket], "size": 7,
                            "line": {"color": "rgba(26,26,25,0.9)", "width": 1}},
                    customdata=subset["mean_sentiment"],
                    hovertemplate="%{y:,.2f}<br>sentiment %{customdata:.3f}"
                                  "<extra>" + bucket + "</extra>",
                )
            )
    return apply_theme(figure, title=f"{ticker} price with news days marked",
                       y_title="Price", height=420)


def sentiment_gauge(compound: float) -> go.Figure:
    """A compact gauge showing a single headline's sentiment score."""
    color = UP_COLOR if compound > 0.05 else DOWN_COLOR if compound < -0.05 else STATUS_WARNING
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=compound,
            number={"font": {"size": 34, "color": "#ffffff"}, "valueformat": ".3f"},
            gauge={
                "axis": {"range": [-1, 1], "tickcolor": INK_MUTED,
                         "tickfont": {"color": INK_MUTED, "size": 10}},
                "bar": {"color": color, "thickness": 0.7},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [-1, -0.05], "color": "rgba(208,59,59,0.16)"},
                    {"range": [-0.05, 0.05], "color": "rgba(250,178,25,0.16)"},
                    {"range": [0.05, 1], "color": "rgba(12,163,12,0.16)"},
                ],
            },
        )
    )
    figure = apply_theme(figure, height=240, showlegend=False)
    figure.update_layout(margin={"l": 30, "r": 30, "t": 20, "b": 10})
    return figure
