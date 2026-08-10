# MarketSense AI

**Financial news sentiment and stock reaction prediction** — an NLP and machine
learning pipeline that scores 119,001 financial messages across 79 US companies
with three sentiment engines, aligns each one to the trading session it could
actually influence, and runs a controlled experiment on whether news sentiment
improves short-term stock movement prediction beyond price data alone.

> For educational and research purposes only. This application does not
> constitute investment advice.

---

## The research question

**Can financial news sentiment provide useful information about short-term stock
price direction?**

Most projects in this space train one classifier on everything and report an
accuracy figure. That tells you nothing about where the performance came from.
This project is built as a controlled experiment instead: the same model is
trained twice, on **identical rows** with an **identical chronological split**,
differing only in whether the news features are present. The change in ROC-AUC
is then attributable to the news layer, and a paired bootstrap says whether that
change is distinguishable from noise.

Supporting questions the app answers from data: which companies receive the most
positive and negative coverage, whether strongly negative coverage corresponds
with worse subsequent returns, and how news volume relates to volatility.

---

## Headline results

Produced by `python scripts/run_experiment.py`; reproduced in
[`reports/experiment_report.md`](reports/experiment_report.md) and
[`reports/experiment_results.json`](reports/experiment_results.json).

**Dataset:** 119,001 messages · 79 companies · 10,455 ticker-sessions ·
17 market features + 19 sentiment features · 2014-01-02 to 2016-03-31
**Split:** train 2014-01-02 → 2015-05-08 (5,643 rows) · validation 2015-05-11 →
2015-10-19 (2,605) · test 2015-10-20 → 2016-03-31 (2,207)

### 1. The sentiment engines work

Benchmarked on held-out sentences from the Financial PhraseBank, a corpus of
financial news sentences labelled by annotators with finance domain knowledge
(4,217 sentences, 1,055 held out):

| Engine | Accuracy | Macro F1 |
|---|---|---|
| **Trained finance classifier** (TF-IDF + logistic regression) | **0.7915** | **0.7368** |
| Loughran-McDonald finance lexicon | 0.5820 | 0.4740 |
| VADER (general purpose) | 0.5773 | 0.5246 |

Training on finance-specific labelled data lifts three-class sentiment accuracy
by **21.4 percentage points** over a general-purpose lexicon. The NLP layer is
doing real work.

### 2. But sentiment does not improve next-day prediction

Paired comparison on the same test rows, next-session direction:

| Model | Market only | Market + sentiment | Difference | 95% bootstrap CI |
|---|---|---|---|---|
| Gradient Boosting | **0.5413** | 0.5316 | −0.0097 | [−0.0180, −0.0025] |
| XGBoost | 0.5406 | 0.5306 | −0.0101 | [−0.0188, −0.0019] |
| Random Forest | 0.5245 | 0.5151 | −0.0095 | [−0.0192, −0.0000] |
| Logistic Regression | 0.5008 | 0.5025 | +0.0017 | [−0.0092, +0.0113] |

Sentiment features **alone** score 0.4913 to 0.4975 ROC-AUC — indistinguishable
from chance. The majority-class baseline accuracy is 0.5261; the best
market-only model reaches 0.5473.

The result holds at longer horizons. At two sessions the effect is −0.0029 to
−0.0125; at five sessions it is −0.0030 to +0.0007, with every confidence
interval straddling zero except the boosted models at short horizons, which are
significantly *worse* with sentiment included.

**This is a negative result, and it is reported as measured.** Adding 19
sentiment features to a model that already has price and volume information does
not help; for the tree ensembles it hurts slightly, which is the expected
behaviour when extra inputs add variance without adding signal.

### 3. Why — the finding that explains the negative result

| Window | Correlation with mean daily sentiment | p-value |
|---|---|---|
| **Same session (contemporaneous)** | **+0.0271** | **0.0057** |
| Next session (predictive) | −0.0134 | 0.171 |
| Two sessions ahead | −0.0105 | 0.283 |
| Five sessions ahead | −0.0122 | 0.213 |

*n = 10,455 ticker-sessions.*

News sentiment has a small but **statistically significant** relationship with
the return of the session it is attributed to, and **no significant relationship
with any subsequent session**. The information in the news is already in the
price by the closing bell.

That is precisely what market efficiency predicts for widely-followed large-cap
equities, and it explains the modelling result: there is contemporaneous signal
to find, but by the time it could be traded on, it is gone.

Consistent with this, the realised next-session return after strongly negative
coverage (+0.2093%, n = 79) was *higher* than after strongly positive coverage
(+0.0381%, n = 544) — a difference that is not statistically significant
(Welch t = −1.09, p = 0.278) and is best read as noise in small buckets rather
than a contrarian effect.

### 4. Where sentiment ranks when it is included

Top features of the best combined model (native importance):

| Rank | Feature | Importance | Group |
|---|---|---|---|
| 1 | `market_return` | 0.3424 | market |
| 2 | `market_return_5d` | 0.2436 | market |
| 3 | `overnight_return` | 0.0432 | market |
| 4 | `rsi_14` | 0.0259 | market |
| 5 | `relative_volume` | 0.0257 | market |
| 6 | `previous_day_return` | 0.0227 | market |
| 7 | `sentiment_momentum_3d` | 0.0218 | **sentiment** |
| 8 | `abnormal_news_volume` | 0.0201 | **sentiment** |
| 9 | `model_mean_sentiment` | 0.0196 | **sentiment** |
| 10 | `bb_position` | 0.0195 | market |

Three sentiment features reach the top ten, the best at rank 7. Importance says
which features the model *used* — not that using them improved out-of-sample
performance, which the paired bootstrap shows it did not. Reporting both is the
point: a feature-importance chart alone would have implied sentiment was
contributing.

---

## Screenshots

| News overview | Sentiment analytics |
|---|---|
| ![News overview](assets/01_news_overview.png) | ![Sentiment analytics](assets/03_sentiment_analytics.png) |

![News to market reaction](assets/02_news_reaction.png)

---

## Architecture

```
   Financial message corpus                Daily OHLCV
   (119,001 messages, 79 tickers)          (79 tickers)
              │                                  │
              ▼                                  │
   ┌───────────────────────┐                     │
   │  Sentiment engines    │                     │
   │  VADER                │                     │
   │  Loughran-McDonald    │                     │
   │  Trained classifier   │                     │
   │  (FinBERT: optional)  │                     │
   └──────────┬────────────┘                     │
              ▼                                  │
   ┌───────────────────────┐                     │
   │  Session alignment    │                     │
   │  UTC → US/Eastern     │                     │
   │  post-close → next    │                     │
   │  roll over holidays   │                     │
   └──────────┬────────────┘                     │
              ▼                                  ▼
   ┌───────────────────────┐        ┌────────────────────────┐
   │ Daily news aggregates │        │   Market features      │
   │ volume · mean · std   │        │ momentum · RSI · vol   │
   │ extremes · shares     │        │ volume · MA ratios     │
   │ momentum · abnormal   │        │ market context         │
   └──────────┬────────────┘        └───────────┬────────────┘
              └───────────┬──────────────────-──┘
                          ▼  inner join on (ticker, session)
              ┌───────────────────────────┐
              │  Chronological split      │
              │  cut on calendar dates    │
              └─────────────┬─────────────┘
                            ▼
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
  ┌───────────┐    ┌─────────────────┐   ┌─────────────┐
  │ Market    │    │ Market +        │   │ Sentiment   │
  │ only      │    │ sentiment       │   │ only        │
  └─────┬─────┘    └────────┬────────┘   └──────┬──────┘
        └───────────────────┼───────────────────┘
                            ▼
              ┌───────────────────────────┐
              │  Paired bootstrap on the  │
              │  ROC-AUC difference       │
              └─────────────┬─────────────┘
                            ▼
                   ┌────────────────┐
                   │ Streamlit app  │
                   │ 6 pages        │
                   └────────────────┘
```

---

## Data

**Message corpus.** The StockNet dataset (Xu & Cohen, ACL 2018), a research
corpus of public financial-news and market-commentary messages referencing the
cashtag of each of 87 large-cap US tickers, published with matching daily OHLCV
at [yumoxu/stocknet-dataset](https://github.com/yumoxu/stocknet-dataset).

- 119,001 messages ingested and aligned
- 79 companies retained after requiring at least 3 messages per session
- 10,478 ticker-sessions, 2014-01-02 to 2016-03-31
- Price history 2012-09-04 to 2017-09-01, which supplies the warm-up window for
  trailing indicators and the forward returns after the last news day

**Sentiment benchmark.** The Financial PhraseBank (Malo, Sinha, Korhonen,
Wallenius & Takala, 2014) — 4,217 sentences from financial news, each labelled by
5–8 annotators with a finance background. Used to train and to benchmark the
engines, not for the market experiment.

**What is committed.** Only derived aggregates plus a 4,000-row illustrative
message sample, so the repository stays a few megabytes and no third-party
corpus is redistributed wholesale. Rebuild everything with:

```bash
git clone --depth 1 https://github.com/yumoxu/stocknet-dataset.git data/raw/stocknet-dataset
python scripts/build_sentiment_model.py          # downloads the PhraseBank, trains + benchmarks
python scripts/build_dataset.py --corpus data/raw/stocknet-dataset
python scripts/run_experiment.py
```

**Optional live layer.** The dashboard can fetch current headlines through
`yfinance` and score them with the same engines. It is strictly a convenience:
no published number depends on it, and the app is fully functional without
network access.

---

## Sentiment methodology

Three engines, chosen to be complementary rather than redundant:

1. **VADER** — general-purpose, social-media-tuned, rule-based. No finance
   vocabulary at all, which is exactly why it is the baseline.
2. **Loughran-McDonald** — the finance sentiment word lists built by reading
   corporate filings and reclassifying words that general dictionaries get wrong
   in a financial context. *Liability*, *crude*, *charge* and *tax* are negative
   in everyday English and routine in finance.
3. **Trained classifier** — TF-IDF over unigrams and bigrams into a logistic
   regression, fitted on the Financial PhraseBank. The only engine that *learns*
   from finance-specific labelled data, so it captures multi-word cues such as
   "below expectations" or "raised guidance" that a bag of single words cannot.

**FinBERT** is implemented as an optional fourth engine
(`src/sentiment/engines.py::FinBertEngine`, `requirements-finbert.txt`). It is
not enabled by default: the weights are several hundred megabytes, which is
impractical on free application hosting. The deployed demo uses the three
lightweight engines and loses no functionality.

Per message each engine produces positive, neutral and negative scores, a label,
a confidence, and a compound score in [−1, 1].

---

## Aligning news with trading sessions

This is where a news-and-markets study most often leaks future information, and
it is the part of this project worth reading the code for.

A message published at 21:30 UTC lands **after** the New York close. It cannot
have moved that day's closing price. Attributing it to that day and then
predicting the same day's close-to-close return hands the model the answer.

The rule applied to every message (`src/data/alignment.py`):

1. convert the publication timestamp from UTC to `America/New_York`, honouring
   daylight saving;
2. if it is at or after 16:00 local, roll to the next calendar day;
3. roll forward over weekends and market holidays until a real trading session
   is reached, using the exchange calendar implied by the price data.

**30.3% of the corpus fell after the close** and was rolled forward. The tests in
[`tests/test_alignment.py`](tests/test_alignment.py) assert that no message is
ever attributed to a session that precedes its publication, and that a post-close
message never lands on its own publication day.

---

## Feature groups

| Group | Count | Features |
|---|---|---|
| **Market** | 17 | `previous_day_return`, `return_3d/5d/10d`, `overnight_return`, `high_low_range`, `close_to_sma5/20`, `sma5_to_sma20`, `rsi_14`, `volatility_5d/20d`, `relative_volume`, `bb_position`, `macd_hist`, `market_return`, `market_return_5d` |
| **Sentiment** | 19 | `headline_count`, `log_headline_count`, `mean_sentiment`, `median_sentiment`, `sentiment_std`, `max_positive_sentiment`, `max_negative_sentiment`, `positive_share`, `negative_share`, `neutral_share`, `net_sentiment`, `sentiment_momentum_3d`, `sentiment_change`, `abnormal_news_volume`, `model_positive_share`, `model_negative_share`, `model_mean_sentiment`, `lexicon_mean_sentiment`, `lexicon_net_tone` |

The market block is deliberately conventional: it exists to be a fair control
that the sentiment block has to beat. `abnormal_news_volume` is measured against
each ticker's own trailing 20-session average, so a mega-cap with permanently
heavy coverage is not flagged as perpetually newsworthy.

---

## Experimental design

- **Identical rows.** The market-only and market-plus-sentiment models are
  trained on exactly the same observations, produced by an inner join on
  `(ticker, session_date)`. Any difference is the news layer, not the sample.
- **Chronological splitting on dates.** The cut is made on the sorted list of
  unique sessions, never on row position, so one trading day can never appear in
  two partitions. `assert_no_overlap` fails the run otherwise.
- **60/20/20 rather than 70/15/15.** The corpus spans roughly two years; a
  70/15/15 cut would leave a test window of about four months. Trading some
  training data for a materially more reliable held-out estimate is the better
  deal here.
- **Paired bootstrap.** Resampling the test *rows* rather than each model
  independently preserves the pairing, giving a confidence interval for the
  ROC-AUC difference itself. That is what turns "0.5413 versus 0.5316" into a
  statement about whether the gap is real.
- **A diagnostic third arm.** Sentiment-only models are trained so that a gain in
  the combined model could be attributed to interaction rather than standalone
  signal. Here they score at chance, which is itself informative.

---

## Running it

```bash
git clone https://github.com/<your-username>/marketsense-ai.git
cd marketsense-ai

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The app opens at `http://localhost:8501` and works immediately against the
bundled snapshot — no API key, no network access required.

Optional FinBERT support: `pip install -r requirements-finbert.txt`.

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest                    # 95 tests
pytest -m "not slow"      # skips the in-app model training test
```

### Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io) choose **New app**, select
   the repository and branch, and set the main file to `app.py`.
3. Deploy. No secrets or environment variables are needed. Keep
   `requirements.txt` (not the FinBERT variant) as the install file — the free
   tier does not have the memory for transformer weights.

---

## Project structure

```
marketsense-ai/
├── app.py                          # Streamlit application (6 pages)
├── config/settings.py              # every tunable constant
├── data/
│   ├── raw/                        # source corpus (gitignored)
│   └── snapshot/                   # committed derived dataset
├── src/
│   ├── data/       corpus.py · alignment.py · loaders.py
│   ├── sentiment/  base.py · engines.py
│   ├── features/   news_features.py · market_features.py · dataset.py
│   ├── models/     splits.py · registry.py · experiment.py
│   ├── evaluation/ metrics.py · reaction.py · explainability.py
│   ├── visualization/ theme.py · charts.py
│   └── utils/      logging_utils.py
├── scripts/
│   ├── build_sentiment_model.py    # train + benchmark the sentiment engines
│   ├── build_dataset.py            # corpus → aligned, aggregated snapshot
│   └── run_experiment.py           # produce every published number
├── models/                         # fitted artefacts (gitignored)
├── reports/                        # generated metrics, JSON + Markdown
├── tests/                          # 95 tests
└── resume_bullets.md
```

---

## Interesting findings

- **The trained finance classifier beats general-purpose sentiment by 21.4
  percentage points** on human-labelled financial sentences (0.7915 vs 0.5773).
  Domain-specific training matters far more than model complexity here.
- **30.3% of financial messages arrive after the closing bell.** Any study that
  skips timestamp alignment is silently training on roughly a third of its news
  from the future.
- **Sentiment is contemporaneous, not predictive** (+0.0271 same session,
  p = 0.006; −0.0134 next session, p = 0.171). This single comparison explains
  the entire modelling result.
- **Abnormal news volume correlates −0.0396 with 20-day volatility**
  (p = 5.0 × 10⁻⁵, Spearman −0.0938). The sign is counter-intuitive and probably
  reflects the measure's construction — abnormal volume is normalised within each
  ticker, so consistently heavily-covered volatile names sit near 1.0 — rather
  than a real "quiet news, wild prices" effect. Reported with that caveat rather
  than dressed up.
- **Coverage tone is positively skewed:** the average daily sentiment across the
  panel is +0.094, and 72.6% of ticker-sessions carry a net-positive tone.
  Companies publicise good news more readily than bad, so a positive average is
  the baseline, not a bullish signal.

## Limitations

- The corpus spans roughly two years of one market regime and covers large-cap US
  names with heavy coverage. Neither the sentiment distribution nor the reaction
  pattern should be extrapolated beyond that.
- Message text is short and informal. Cashtag-tagged posts are noisier than
  curated newswire copy and a meaningful fraction is automated or promotional.
- Daily aggregation discards intraday timing: a headline at 09:35 and one at
  15:55 are treated identically.
- No entity resolution. A message mentioning a company is not distinguished from
  one about it, and there is no weighting by publisher reach.
- Strongly-negative sessions are rare (79 of 10,455), so the negative bucket's
  statistics are noisy.
- The target is direction, not magnitude. A model can be right about direction and
  wrong about everything that matters economically.

## Future work

- Intraday alignment: match headlines to the next *hour* rather than the next
  session, where the contemporaneous signal appears to live
- Event classification (earnings, guidance, M&A, litigation) rather than
  undifferentiated sentiment
- Sentiment *surprise* — deviation from a ticker's own coverage baseline — instead
  of the level
- Volatility and volume as targets, which the contemporaneous result suggests may
  be more tractable than direction
- FinBERT scores precomputed offline and shipped in the snapshot, so the
  transformer's output is available without a transformer at serving time

## Tech stack

Python 3.11 · pandas · NumPy · scikit-learn · XGBoost · SciPy · VADER ·
pysentiment2 (Loughran-McDonald) · Plotly · Streamlit · yfinance · joblib ·
pytest · optional FinBERT via transformers

## Licence

MIT — see [LICENSE](LICENSE). The StockNet corpus and the Financial PhraseBank
remain under their own licences and are not redistributed here.

---

**Disclaimer.** For educational and research purposes only. This application does
not constitute investment advice. The models in this repository do not predict
stock prices reliably, and the central finding is that news sentiment does *not*
improve next-day direction prediction.
