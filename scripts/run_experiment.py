"""Run the full MarketSense AI experiment and write the published reports.

Produces:
* the market-only vs market-plus-sentiment comparison at three horizons,
* a paired bootstrap confidence interval for the ROC-AUC difference,
* feature importances showing where the sentiment block ranks,
* the descriptive news-to-reaction analytics.

Usage:
    python scripts/run_experiment.py
    python scripts/run_experiment.py --horizons 1 --no-bootstrap
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import MODEL_DIR, REPORT_DIR, SENTIMENT_MODEL_REPORT
from src.data.loaders import snapshot_metadata
from src.evaluation.explainability import top_features
from src.evaluation.reaction import (
    contemporaneous_vs_forward,
    event_study,
    news_volume_vs_volatility,
    returns_by_sentiment,
    sentiment_return_correlation,
    sentiment_spread_test,
    ticker_sentiment_ranking,
)
from src.features.dataset import build_dataset
from src.models.experiment import GROUP_LABELS, run_experiment
from src.utils.logging_utils import get_logger

logger = get_logger("run_experiment")


def _json_safe(value):
    """Convert numpy/pandas scalars into JSON-serialisable Python types."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    return str(value)


def run_horizon(horizon: int, n_bootstrap: int) -> dict:
    """Run the experiment for one forward-return horizon."""
    logger.info("=== HORIZON %d SESSION(S) ===", horizon)
    dataset = build_dataset(horizon=horizon)
    result = run_experiment(dataset, n_bootstrap=n_bootstrap)

    report: dict = {
        "horizon": horizon,
        "rows": result.dataset_rows,
        "n_tickers": result.n_tickers,
        "n_market_features": len(dataset.market_features),
        "n_sentiment_features": len(dataset.sentiment_features),
        "market_features": dataset.market_features,
        "sentiment_features": dataset.sentiment_features,
        "date_range": [
            str(dataset.frame["session_date"].min().date()),
            str(dataset.frame["session_date"].max().date()),
        ],
        "split_sizes": result.split.sizes,
        "split_periods": result.split.bounds,
        "class_balance_test": float(result.split.y_test.mean()),
        "baseline": result.baseline.as_dict(),
        "groups": {
            group: {
                "label": GROUP_LABELS[group],
                "models": {
                    key: {
                        "model": model.model_name,
                        "n_features": len(model.feature_names),
                        "validation": model.validation_metrics.as_dict(),
                        "test": model.test_metrics.as_dict(),
                        "confusion_matrix": model.confusion_matrix.tolist(),
                    }
                    for key, model in models.items()
                },
                "best": {
                    "model": result.best_in_group(group).model_name,
                    "test": result.best_in_group(group).test_metrics.as_dict(),
                },
            }
            for group, models in result.results.items()
        },
        "paired_bootstrap": result.comparisons,
        "warnings": result.warnings,
    }

    if horizon == 1:
        enriched = result.best_in_group("market_plus_sentiment")
        importance, method = top_features(
            enriched.pipeline,
            enriched.feature_names,
            features=result.split.X_test[enriched.feature_names],
            target=result.split.y_test,
            top_n=20,
        )
        sentiment_set = set(dataset.sentiment_features)
        importance["is_sentiment"] = importance["feature"].isin(sentiment_set)
        report["top_features"] = importance.to_dict(orient="records")
        report["importance_method"] = method
        report["sentiment_features_in_top10"] = int(
            importance.head(10)["is_sentiment"].sum()
        )
        report["best_sentiment_feature"] = (
            importance.loc[importance["is_sentiment"]].iloc[0]["feature"]
            if importance["is_sentiment"].any()
            else None
        )
        report["best_sentiment_feature_rank"] = (
            int(importance.loc[importance["is_sentiment"]].index[0]) + 1
            if importance["is_sentiment"].any()
            else None
        )

        joblib.dump(
            {
                "pipeline": enriched.pipeline,
                "model_key": enriched.model_key,
                "feature_names": enriched.feature_names,
                "market_features": dataset.market_features,
                "sentiment_features": dataset.sentiment_features,
                "trained_on": result.split.bounds,
            },
            MODEL_DIR / "reaction_model.joblib",
        )

    return report


def run_analytics() -> dict:
    """Compute the descriptive news-to-reaction analytics."""
    logger.info("=== DESCRIPTIVE ANALYTICS ===")
    dataset = build_dataset(horizon=1)
    frame = dataset.frame

    ranking = ticker_sentiment_ranking(frame)
    return {
        "contemporaneous_vs_forward": contemporaneous_vs_forward(frame).to_dict(
            orient="records"
        ),
        "same_day_spread_test": sentiment_spread_test(frame, return_column="same_day_return"),
        "returns_by_sentiment": returns_by_sentiment(frame).to_dict(orient="records"),
        "event_study": event_study(frame).to_dict(orient="records"),
        "spread_test_1d": sentiment_spread_test(frame, return_column="forward_return_1d"),
        "spread_test_5d": sentiment_spread_test(frame, return_column="forward_return_5d"),
        "sentiment_return_correlation": sentiment_return_correlation(frame).to_dict(
            orient="records"
        ),
        "news_volume_vs_volatility": news_volume_vs_volatility(frame),
        "most_positive_tickers": ranking.head(8).to_dict(orient="records"),
        "most_negative_tickers": ranking.tail(8).iloc[::-1].to_dict(orient="records"),
        "overall_mean_sentiment": float(frame["mean_sentiment"].mean()),
        "total_headlines_in_panel": int(frame["headline_count"].sum()),
    }


def write_markdown(report: dict, path: Path) -> None:
    """Render the human-readable experiment report."""
    primary = report["horizons"]["1"]
    lines = [
        "# MarketSense AI - experiment report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Dataset",
        "",
        f"- Ticker-sessions with news and market data: **{primary['rows']:,}**",
        f"- Tickers: **{primary['n_tickers']}**",
        f"- Market features: **{primary['n_market_features']}** · "
        f"Sentiment features: **{primary['n_sentiment_features']}**",
        f"- Date range: **{primary['date_range'][0]} to {primary['date_range'][1]}**",
        f"- Train {primary['split_periods']['train'][0]} to {primary['split_periods']['train'][1]} "
        f"({primary['split_sizes']['train']:,} rows) · "
        f"Validation {primary['split_periods']['validation'][0]} to {primary['split_periods']['validation'][1]} "
        f"({primary['split_sizes']['validation']:,}) · "
        f"Test {primary['split_periods']['test'][0]} to {primary['split_periods']['test'][1]} "
        f"({primary['split_sizes']['test']:,})",
        "",
        "## The experiment: does sentiment add anything?",
        "",
        "| Horizon | Model | Market only (ROC-AUC) | Market + sentiment (ROC-AUC) | Difference | 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for horizon_key, horizon_report in report["horizons"].items():
        for model_key, comparison in horizon_report.get("paired_bootstrap", {}).items():
            lines.append(
                f"| {horizon_key}d | {comparison['model_name']} | "
                f"{comparison['market_only_auc']:.4f} | "
                f"{comparison['market_plus_sentiment_auc']:.4f} | "
                f"{comparison['observed_difference']:+.4f} | "
                f"[{comparison['ci_lower_2.5pct']:+.4f}, {comparison['ci_upper_97.5pct']:+.4f}] |"
            )

    lines += ["", "## All models, 1-session horizon (test window)", "",
              "| Feature group | Model | Accuracy | F1 | ROC-AUC |", "|---|---|---|---|---|"]
    for group, group_report in primary["groups"].items():
        for model in group_report["models"].values():
            test = model["test"]
            auc = f"{test['roc_auc']:.4f}" if test["roc_auc"] is not None else "n/a"
            lines.append(
                f"| {group_report['label']} | {model['model']} | "
                f"{test['accuracy']:.4f} | {test['f1']:.4f} | {auc} |"
            )
    baseline = primary["baseline"]
    lines.append(
        f"| Baseline | Majority class | {baseline['accuracy']:.4f} | "
        f"{baseline['f1']:.4f} | n/a |"
    )

    lines += ["", "## Feature importance", "",
              f"Method: {primary.get('importance_method', 'n/a')}. "
              f"Sentiment features in the top 10: "
              f"**{primary.get('sentiment_features_in_top10', 0)}**.", ""]
    for i, row in enumerate(primary.get("top_features", [])[:12], start=1):
        tag = " *(sentiment)*" if row.get("is_sentiment") else ""
        lines.append(f"{i}. `{row['feature']}` - {row['importance']:.5f}{tag}")

    analytics = report["analytics"]
    spread = analytics["spread_test_1d"]
    lines += ["", "## News-to-reaction analytics", "",
              "### Contemporaneous versus predictive association", "",
              "| Window | Pearson r | p-value | Observations |", "|---|---|---|---|"]
    for row in analytics.get("contemporaneous_vs_forward", []):
        lines.append(
            f"| {row['window']} | {row['pearson_r']:+.4f} | {row['pearson_p']:.3g} | "
            f"{row['observations']:,} |"
        )
    lines += [""]
    if spread.get("status") == "ok":
        lines += [
            f"- Mean next-session return after positive-news days: "
            f"**{spread['mean_positive_pct']:+.4f}%** ({spread['n_positive']:,} observations)",
            f"- Mean next-session return after negative-news days: "
            f"**{spread['mean_negative_pct']:+.4f}%** ({spread['n_negative']:,} observations)",
            f"- Spread: **{spread['spread_pct']:+.4f}%**, Welch t = {spread['t_statistic']:.3f}, "
            f"p = {spread['p_value']:.4f} "
            f"({'significant' if spread['significant_at_5pct'] else 'not significant'} at 5%)",
        ]
    volume = analytics["news_volume_vs_volatility"]
    if volume.get("status") == "ok":
        lines.append(
            f"- Abnormal news volume vs 20-day volatility: Pearson r = "
            f"{volume['pearson_r']:.4f} (p = {volume['pearson_p']:.4g}, "
            f"n = {volume['observations']:,})"
        )

    lines += ["", "---", "",
              "For educational and research purposes only. This is not investment advice.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", path)


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="*", type=int, default=[1, 2, 5])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args()

    n_bootstrap = 0 if args.no_bootstrap else args.bootstrap

    horizons = {str(h): run_horizon(h, n_bootstrap) for h in args.horizons}
    analytics = run_analytics()

    sentiment_report = {}
    if SENTIMENT_MODEL_REPORT.exists():
        with SENTIMENT_MODEL_REPORT.open("r", encoding="utf-8") as handle:
            sentiment_report = json.load(handle)

    combined = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot": snapshot_metadata(),
        "sentiment_engines": sentiment_report.get("engine_benchmark", {}),
        "horizons": horizons,
        "analytics": analytics,
    }
    json_path = REPORT_DIR / "experiment_results.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2, default=_json_safe)
    logger.info("Wrote %s", json_path)

    write_markdown(combined, REPORT_DIR / "experiment_report.md")

    primary = horizons["1"]
    print("\n" + "=" * 76)
    print(f"Rows                     : {primary['rows']:,}  ({primary['n_tickers']} tickers)")
    print(f"Test window              : {primary['split_periods']['test'][0]} to {primary['split_periods']['test'][1]}")
    print("-" * 76)
    for group, group_report in primary["groups"].items():
        best = group_report["best"]
        auc = best["test"]["roc_auc"]
        print(f"{group_report['label']:<28} best={best['model']:<20} AUC={auc:.4f} acc={best['test']['accuracy']:.4f}")
    print(f"{'Majority-class baseline':<28} {'':<25} acc={primary['baseline']['accuracy']:.4f}")
    print("-" * 76)
    for key, comparison in primary.get("paired_bootstrap", {}).items():
        print(
            f"{comparison['model_name']:<22} sentiment effect {comparison['observed_difference']:+.4f} "
            f"AUC  95% CI [{comparison['ci_lower_2.5pct']:+.4f}, {comparison['ci_upper_97.5pct']:+.4f}]"
        )
    print("=" * 76 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
