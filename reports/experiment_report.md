# MarketSense AI - experiment report

Generated: 2026-08-10 22:20 UTC

## Dataset

- Ticker-sessions with news and market data: **10,455**
- Tickers: **79**
- Market features: **17** · Sentiment features: **19**
- Date range: **2014-01-02 to 2016-03-31**
- Train 2014-01-02 to 2015-05-08 (5,643 rows) · Validation 2015-05-11 to 2015-10-19 (2,605) · Test 2015-10-20 to 2016-03-31 (2,207)

## The experiment: does sentiment add anything?

| Horizon | Model | Market only (ROC-AUC) | Market + sentiment (ROC-AUC) | Difference | 95% CI |
|---|---|---|---|---|---|
| 1d | Logistic Regression | 0.5008 | 0.5025 | +0.0017 | [-0.0092, +0.0113] |
| 1d | Random Forest | 0.5245 | 0.5151 | -0.0095 | [-0.0192, -0.0000] |
| 1d | Gradient Boosting | 0.5413 | 0.5316 | -0.0097 | [-0.0180, -0.0025] |
| 1d | XGBoost | 0.5406 | 0.5306 | -0.0101 | [-0.0188, -0.0019] |
| 2d | Logistic Regression | 0.4825 | 0.4797 | -0.0029 | [-0.0133, +0.0070] |
| 2d | Random Forest | 0.4702 | 0.4670 | -0.0032 | [-0.0108, +0.0044] |
| 2d | Gradient Boosting | 0.5038 | 0.4921 | -0.0117 | [-0.0193, -0.0036] |
| 2d | XGBoost | 0.4980 | 0.4854 | -0.0125 | [-0.0219, -0.0030] |
| 5d | Logistic Regression | 0.5227 | 0.5213 | -0.0014 | [-0.0077, +0.0053] |
| 5d | Random Forest | 0.5082 | 0.5057 | -0.0025 | [-0.0087, +0.0038] |
| 5d | Gradient Boosting | 0.5017 | 0.5023 | +0.0007 | [-0.0051, +0.0063] |
| 5d | XGBoost | 0.5137 | 0.5107 | -0.0030 | [-0.0099, +0.0038] |

## All models, 1-session horizon (test window)

| Feature group | Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Market features only | Logistic Regression | 0.4875 | 0.4607 | 0.5008 |
| Market features only | Random Forest | 0.5356 | 0.5787 | 0.5245 |
| Market features only | Gradient Boosting | 0.5473 | 0.6153 | 0.5413 |
| Market features only | XGBoost | 0.5406 | 0.5983 | 0.5406 |
| Market + news sentiment | Logistic Regression | 0.4907 | 0.4658 | 0.5025 |
| Market + news sentiment | Random Forest | 0.5247 | 0.5602 | 0.5151 |
| Market + news sentiment | Gradient Boosting | 0.5419 | 0.6083 | 0.5316 |
| Market + news sentiment | XGBoost | 0.5369 | 0.5976 | 0.5306 |
| News sentiment only | Logistic Regression | 0.4921 | 0.5141 | 0.4959 |
| News sentiment only | Random Forest | 0.4957 | 0.5138 | 0.4975 |
| News sentiment only | Gradient Boosting | 0.5093 | 0.5704 | 0.4913 |
| News sentiment only | XGBoost | 0.4943 | 0.5437 | 0.4917 |
| Baseline | Majority class | 0.5261 | 0.6894 | n/a |

## Feature importance

Method: native. Sentiment features in the top 10: **3**.

1. `market_return` - 0.34236
2. `market_return_5d` - 0.24361
3. `overnight_return` - 0.04325
4. `rsi_14` - 0.02592
5. `relative_volume` - 0.02566
6. `previous_day_return` - 0.02266
7. `sentiment_momentum_3d` - 0.02181 *(sentiment)*
8. `abnormal_news_volume` - 0.02009 *(sentiment)*
9. `model_mean_sentiment` - 0.01962 *(sentiment)*
10. `bb_position` - 0.01948
11. `close_to_sma5` - 0.01845
12. `high_low_range` - 0.01812

## News-to-reaction analytics

### Contemporaneous versus predictive association

| Window | Pearson r | p-value | Observations |
|---|---|---|---|
| Same session (contemporaneous) | +0.0271 | 0.00566 | 10,455 |
| Next session (predictive) | -0.0134 | 0.171 | 10,455 |
| Two sessions ahead | -0.0105 | 0.283 | 10,455 |
| Five sessions ahead | -0.0122 | 0.213 | 10,455 |

- Mean next-session return after positive-news days: **+0.0381%** (544 observations)
- Mean next-session return after negative-news days: **+0.2093%** (79 observations)
- Spread: **-0.1712%**, Welch t = -1.091, p = 0.2780 (not significant at 5%)
- Abnormal news volume vs 20-day volatility: Pearson r = -0.0396 (p = 5.014e-05, n = 10,455)

---

For educational and research purposes only. This is not investment advice.
