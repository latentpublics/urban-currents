"""`silent_sources` stops including `failed_sources` (phase 1Q, Q3).

The exclusion was always meant to be there — `silent_sources` skipped any
source "already counted as a failure" — but it read the stage, and L0 keeps a
dead collector's stage OK on purpose. So from 1L to 1Q a failed arXiv was in
both lists (2026-09-17..27 and 10-06 in `content/runs_log/`, left as written).

The narrowing must be exactly that wide: true silence (a 200 with nothing in
it) stays silent, and the day still publishes.
"""

from __future__ import annotations

from datetime import date

from pipeline.metrics import Run
from pipeline.outcome import PUBLISHED, decide, failed_sources, silent_sources

DAY = date(2026, 10, 6)


def _all_ok(run: Run) -> None:
    run.metrics.stages.update({
        "collect.arxiv": "OK", "collect.openalex": "OK", "collect": "OK",
        "summarize": "OK", "classify": "OK", "select": "OK", "issue": "OK",
    })


def test_the_10_06_row_now_says_failed_and_not_silent(repo):
    """The committed 2026-10-06 facts, through `decide()` over the daily's
    seven-day window. 🔴 And still published (L0)."""
    run = Run.for_date(DAY)
    _all_ok(run)
    run.observe_source("collect.arxiv", failed_all=True, http_status=406, items=0,
                       windows=1, windows_failed=1)
    run.count("openalex_fetched", 311)

    outcome = decide(run, DAY, published_count=5, window_days=7)

    assert outcome.status == PUBLISHED and outcome.published == 5
    assert outcome.failed_sources == ["collect.arxiv"]
    assert outcome.silent_sources == []



def test_a_failed_source_is_failed_not_silent_over_a_real_window(repo):
    """1L's own test of this used `window_days=1`, where `silent_sources`
    returns [] for every input — so it passed without ever reaching the stage
    check that was wrong. The daily window is seven days."""
    run = Run.for_date(DAY)
    _all_ok(run)
    run.observe_source("collect.arxiv", windows=1, windows_failed=1, failed_all=True)
    run.count("openalex_fetched", 9)

    assert failed_sources(run) == ["collect.arxiv"]
    assert silent_sources(run, window_days=7) == []


def test_true_silence_is_still_silence(repo):
    """200, a feed, zero entries: the narrowing must not swallow this."""
    run = Run.for_date(DAY)
    _all_ok(run)
    run.observe_source("collect.arxiv", windows=1, windows_failed=0, failed_all=False,
                       http_status=200, total_results=0)
    run.count("openalex_fetched", 9)

    assert silent_sources(run, window_days=7) == ["collect.arxiv"]
    assert failed_sources(run) == []


def test_one_source_failed_and_the_other_silent_are_told_apart(repo):
    run = Run.for_date(DAY)
    _all_ok(run)
    run.observe_source("collect.arxiv", failed_all=True)
    run.observe_source("collect.openalex", failed_all=False)

    assert failed_sources(run) == ["collect.arxiv"]
    assert silent_sources(run, window_days=7) == ["collect.openalex"]


def test_a_backfill_that_lost_one_window_is_still_silent_if_empty(repo):
    """`failed_all` is every window, not any. A partial loss that also returned
    nothing is not blindness and stays where it was."""
    run = Run.for_date(DAY)
    _all_ok(run)
    run.observe_source("collect.arxiv", windows=2, windows_failed=1, failed_all=False)
    run.count("openalex_fetched", 9)
    assert silent_sources(run, window_days=7) == ["collect.arxiv"]


def test_the_silence_error_line_no_longer_names_a_failed_source(repo):
    run = Run.for_date(DAY)
    _all_ok(run)
    run.observe_source("collect.arxiv", failed_all=True)
    run.count("openalex_fetched", 9)
    decide(run, DAY, published_count=3, window_days=7)
    errors = " ".join(run.metrics.errors)
    assert "reported OK and returned nothing" not in errors
    assert "failed every request" in errors
