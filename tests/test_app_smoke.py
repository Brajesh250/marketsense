"""Smoke tests for the Streamlit application.

``AppTest`` executes the real script in-process, so these catch import errors,
bad widget wiring and page-level exceptions without needing a browser.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import NEWS_DAILY_FILE, PRICES_FILE

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

# The ML Lab trains nine models and is exercised by its own longer test.
QUICK_PAGES = [
    "Market News Overview",
    "Sentiment Analytics",
    "News to Market Reaction",
    "Headline Analyzer",
    "Methodology",
]

pytestmark = pytest.mark.skipif(
    not (NEWS_DAILY_FILE.exists() and PRICES_FILE.exists()),
    reason="bundled snapshot not present in this checkout",
)


def _run_page(page: str, timeout: int = 600):
    """Run the app, select ``page`` in the sidebar, and return the app state."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=timeout)
    app.run()
    assert not app.exception, f"app failed on first render: {app.exception}"
    app.sidebar.radio[0].set_value(page).run()
    return app


@pytest.mark.parametrize("page", QUICK_PAGES)
def test_page_renders_without_exception(page: str) -> None:
    """Every page must render cleanly against the bundled snapshot."""
    app = _run_page(page)
    assert not app.exception, f"{page} raised: {app.exception}"


def test_landing_page_shows_corpus_metrics() -> None:
    """The overview must report corpus size and the after-close share."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=600)
    app.run()
    assert not app.exception
    labels = [metric.label for metric in app.metric]
    assert "Messages analysed" in labels
    assert "Published after the close" in labels


def test_reaction_page_reports_the_central_finding() -> None:
    """The reaction page must contrast same-session and next-session links."""
    app = _run_page("News to Market Reaction")
    assert not app.exception
    body = " ".join(
        element.value
        for element in list(app.markdown) + list(app.subheader) + list(app.header)
    ).lower()
    assert "same session" in body
    assert "contemporaneous" in body
    assert len(app.dataframe) >= 2


def test_headline_analyzer_scores_text() -> None:
    """Entering a headline must produce a per-engine score table."""
    app = _run_page("Headline Analyzer")
    assert not app.exception
    app.text_area[0].set_value(
        "Company reports record quarterly revenue and raises guidance"
    ).run()
    assert not app.exception
    assert len(app.dataframe) >= 1


def test_methodology_page_states_alignment_and_disclaimer() -> None:
    """The methodology page must document alignment and carry the disclaimer."""
    app = _run_page("Methodology")
    assert not app.exception
    body = " ".join(
        element.value
        for element in list(app.markdown) + list(app.subheader) + list(app.header)
    ).lower()
    assert "trading session" in body
    assert "investment advice" in body


@pytest.mark.slow
def test_ml_lab_runs_the_experiment() -> None:
    """The ML Lab must train both feature groups and render a comparison."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=1800)
    app.run()
    app.sidebar.radio[0].set_value("ML Lab").run()
    assert not app.exception, f"ML Lab raised: {app.exception}"
    labels = [metric.label for metric in app.metric]
    assert "Market features" in labels
    assert "Sentiment features" in labels
    assert len(app.dataframe) >= 1
