# Resume bullets — MarketSense AI

Every number below is produced by `scripts/build_sentiment_model.py` and
`scripts/run_experiment.py` and appears in `reports/`. Nothing is estimated.

## Project heading

```
MarketSense AI — Financial News & Sentiment Intelligence
Python, NLP, VADER, Loughran-McDonald, Scikit-learn, Streamlit | GitHub | Live Demo
```

---

## Option 1 — the NLP pipeline

> Engineered an NLP pipeline scoring **119,001 financial news messages** across
> **79 US equities** with three sentiment models (VADER, Loughran-McDonald finance
> lexicon, and a TF-IDF classifier trained on the Financial PhraseBank), lifting
> three-class sentiment accuracy from **57.7% to 79.2%** on 1,055 human-labelled
> held-out sentences.

## Option 2 — the controlled experiment

> Designed a controlled ML experiment comparing market-only against
> sentiment-enhanced classifiers on **10,455 ticker-sessions** using leakage-free
> chronological validation, finding news sentiment changed test ROC-AUC from
> **0.5413 to 0.5316** (95% paired-bootstrap CI **[−0.018, −0.003]**) — a
> reproducible negative result rather than an overstated one.

## Option 3 — the analytical insight

> Built timestamp-aware market alignment routing the **30.3%** of messages
> published after the closing bell to the next session, and showed sentiment
> correlates **+0.027 (p=0.006)** with the same-session return but **−0.013
> (p=0.17)** with the next — evidence that headline information is priced in
> before it can be traded.

---

## The two strongest, ATS-optimised

**1.**
> Engineered an NLP and ML pipeline scoring **119,001 financial news messages**
> across **79 equities** using VADER, the Loughran-McDonald finance lexicon and a
> TF-IDF classifier trained on the Financial PhraseBank, improving three-class
> sentiment accuracy from **57.7% to 79.2%** on human-labelled held-out data.

**2.**
> Quantified news impact on **10,455 ticker-sessions** by benchmarking market-only
> against sentiment-enhanced models under chronological validation with
> timestamp-aware session alignment, establishing via paired bootstrap that
> sentiment shifted ROC-AUC by **−0.010 [−0.018, −0.003]** and was
> **contemporaneous (r=+0.027, p=0.006), not predictive**.

---

## Talking points for interviews

**"Why is a negative result a good thing here?"**
Because it is the correct one, and I can prove it three ways. The paired
bootstrap shows the ROC-AUC change is negative with a confidence interval
excluding zero for the boosted models. Sentiment-only models score 0.491–0.498,
which is chance. And the correlation analysis shows *why*: sentiment tracks the
same session's return significantly (+0.027, p=0.006) and the next session's not
at all (−0.013, p=0.17). A project that reported "sentiment improves accuracy to
62%" on this data would have a leak somewhere.

**"What was the hardest engineering problem?"**
Timestamp alignment. 30.3% of the corpus was published after the New York close,
so attributing it to the publication day would have meant training on news the
market had not seen when that day's price was set. The fix converts UTC to
exchange local time, rolls post-close messages to the next day, then rolls
forward across weekends and holidays using the exchange calendar from the price
data. There are dedicated tests asserting no message is ever attributed to a
session before it was published.

**"How do you know the comparison is fair?"**
The two models share the same rows, the same split, and the same
hyper-parameters. The dataset is built by an inner join, so a row exists only if
both news and market features are available. The only difference between the arms
is the presence of the 19 sentiment columns.

**"What would you do with more time?"**
Move to intraday alignment. The contemporaneous result says the signal exists but
decays within the session, so hourly resolution is where I would look next —
along with event classification instead of undifferentiated sentiment, since
"earnings beat" and "CEO resigns" are not the same news even at identical
sentiment scores.
