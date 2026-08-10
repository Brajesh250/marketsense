"""Train and benchmark the finance sentiment classifier.

The Financial PhraseBank (Malo, Sinha, Korhonen, Wallenius & Takala, 2014) is a
corpus of sentences drawn from financial news, each labelled positive, negative
or neutral by 5-8 annotators with a background in finance. It is the standard
public benchmark for finance-domain sentiment.

This script does two things:

1. Trains a TF-IDF plus logistic-regression classifier on the corpus and
   persists it, so the application has a sentiment model that actually learned
   from finance-specific labelled data.
2. Benchmarks that classifier against VADER and the Loughran-McDonald lexicon
   on the *same held-out sentences*, which is what makes the comparison in the
   README a measurement rather than an assertion.

The corpus is licensed for research use. It is not redistributed in this
repository; the script downloads it on demand.

Usage:
    python scripts/build_sentiment_model.py
    python scripts/build_sentiment_model.py --archive data/raw/FinancialPhraseBank-v1.0.zip
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import RANDOM_STATE, SENTIMENT_MODEL_FILE, SENTIMENT_MODEL_REPORT
from src.sentiment.base import LABELS, clean_text
from src.sentiment.engines import LexiconEngine, TrainedModelEngine, VaderEngine
from src.utils.logging_utils import get_logger

logger = get_logger("build_sentiment_model")

SOURCE_URL = (
    "https://raw.githubusercontent.com/neoyipeng2018/FinancialPhraseBank-v1.0/"
    "main/FinancialPhraseBank-v1.0.zip"
)
CITATION = (
    "Malo, P., Sinha, A., Korhonen, P., Wallenius, J. and Takala, P. (2014). "
    "Good debt or bad debt: Detecting semantic orientations in economic texts. "
    "Journal of the Association for Information Science and Technology."
)
# The 66%-agreement subset balances corpus size against label reliability.
DEFAULT_MEMBER = "FinancialPhraseBank-v1.0/Sentences_66Agree.txt"


def download_archive(destination: Path) -> Path:
    """Download the PhraseBank archive if it is not already present."""
    if destination.exists():
        logger.info("Using existing archive at %s", destination)
        return destination

    import urllib.request

    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Financial PhraseBank from %s", SOURCE_URL)
    urllib.request.urlretrieve(SOURCE_URL, destination)  # noqa: S310 - fixed https URL
    return destination


def load_phrasebank(archive: Path, member: str = DEFAULT_MEMBER) -> pd.DataFrame:
    """Parse ``sentence@label`` lines out of the archive.

    Args:
        archive: Path to ``FinancialPhraseBank-v1.0.zip``.
        member: Which agreement-level file to read.

    Returns:
        A frame with ``sentence`` and ``label`` columns.

    Raises:
        FileNotFoundError: If the archive or the member is missing.
    """
    if not archive.exists():
        raise FileNotFoundError(f"PhraseBank archive not found at {archive}")

    with zipfile.ZipFile(archive) as bundle:
        if member not in bundle.namelist():
            raise FileNotFoundError(f"{member} not present in {archive}")
        raw = bundle.read(member).decode("latin-1")

    records: list[tuple[str, str]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or "@" not in line:
            continue
        sentence, _, label = line.rpartition("@")
        label = label.strip().lower()
        if label in LABELS and sentence.strip():
            records.append((sentence.strip(), label))

    frame = pd.DataFrame(records, columns=["sentence", "label"])
    logger.info(
        "Loaded %d labelled sentences (%s)",
        len(frame),
        ", ".join(f"{k}={v}" for k, v in frame["label"].value_counts().items()),
    )
    return frame


def train_classifier(frame: pd.DataFrame) -> tuple[object, dict]:
    """Fit the TF-IDF classifier and evaluate it on a stratified holdout."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    texts = frame["sentence"].map(clean_text)
    labels = frame["label"]

    # A stratified random split is correct here: PhraseBank sentences are
    # independent statements with no time ordering, unlike the market panel.
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=RANDOM_STATE, stratify=labels
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=4.0,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
        "report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }
    logger.info(
        "Trained classifier: accuracy %.4f, macro F1 %.4f on %d held-out sentences",
        metrics["accuracy"], metrics["macro_f1"], metrics["n_test"],
    )
    return pipeline, {"holdout": metrics, "X_test": X_test, "y_test": y_test}


def benchmark_engines(
    pipeline, X_test: pd.Series, y_test: pd.Series
) -> dict[str, dict]:
    """Score VADER, the LM lexicon and the trained model on identical sentences."""
    from sklearn.metrics import accuracy_score, f1_score

    texts = X_test.tolist()
    truth = y_test.tolist()

    engines = {
        "vader": VaderEngine(),
        "loughran_mcdonald": LexiconEngine(),
        "trained_classifier": TrainedModelEngine(pipeline),
    }

    results: dict[str, dict] = {}
    for key, engine in engines.items():
        scored = engine.score_batch(texts)
        predictions = scored["label"].tolist()
        results[key] = {
            "display_name": getattr(engine, "display_name", key),
            "accuracy": float(accuracy_score(truth, predictions)),
            "macro_f1": float(f1_score(truth, predictions, average="macro", zero_division=0)),
            "weighted_f1": float(
                f1_score(truth, predictions, average="weighted", zero_division=0)
            ),
            "predicted_label_share": {
                str(label): float(share)
                for label, share in pd.Series(predictions).value_counts(normalize=True).items()
            },
        }
        logger.info(
            "%-22s accuracy %.4f  macro F1 %.4f",
            key, results[key]["accuracy"], results[key]["macro_f1"],
        )
    return results


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/raw/FinancialPhraseBank-v1.0.zip"),
        help="Local path for the PhraseBank archive (downloaded if absent).",
    )
    parser.add_argument("--member", default=DEFAULT_MEMBER)
    args = parser.parse_args()

    archive = download_archive(args.archive)
    frame = load_phrasebank(archive, args.member)

    pipeline, training = train_classifier(frame)
    benchmark = benchmark_engines(pipeline, training["X_test"], training["y_test"])

    SENTIMENT_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": list(pipeline.classes_),
            "trained_on": args.member,
            "citation": CITATION,
        },
        SENTIMENT_MODEL_FILE,
    )
    logger.info("Saved sentiment model to %s", SENTIMENT_MODEL_FILE)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus": {
            "name": "Financial PhraseBank v1.0",
            "member": args.member,
            "citation": CITATION,
            "source_url": SOURCE_URL,
            "n_sentences": int(len(frame)),
            "label_counts": {k: int(v) for k, v in frame["label"].value_counts().items()},
        },
        "trained_classifier_holdout": training["holdout"],
        "engine_benchmark": benchmark,
    }
    with SENTIMENT_MODEL_REPORT.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    logger.info("Wrote %s", SENTIMENT_MODEL_REPORT)

    print("\n" + "=" * 68)
    print(f"Financial PhraseBank sentences : {len(frame):,}")
    print(f"Held-out sentences             : {training['holdout']['n_test']:,}")
    print("-" * 68)
    for key, stats in sorted(benchmark.items(), key=lambda kv: -kv[1]["accuracy"]):
        print(f"{stats['display_name']:<42} acc={stats['accuracy']:.4f}  macroF1={stats['macro_f1']:.4f}")
    print("=" * 68 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
