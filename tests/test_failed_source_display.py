"""A source that failed is not described as one that answered (issue #2).

Two facts, two sentences. A silent day: *arXiv answered and returned nothing*.
A failed day: *arXiv did not answer us*. The `no arXiv` mark stands on both,
because either way the issue covers half the scope.

The rows written between 1L and issue #2 carry a failed source in **both**
fields and are never rewritten, so the display has to resolve them: failure
wins, and a source gets one sentence per day. The committed rows themselves are
used here, not lookalikes, because those are the pages that would contradict
themselves.

Every assertion is about the rendered string, not about a list a helper
returned: 1L's own guard for this passed for three weeks without reaching the
line that was wrong.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import shutil
from datetime import date
from pathlib import Path

import pytest

from pipeline.models import Headline, Issue, ScanMeta
from pipeline.outcome import PUBLISHED, Outcome, record

REAL_CONTENT = Path(__file__).resolve().parent.parent / "content"

TAIL = (
    "this day, so this issue covers the rest. The papers below are real — what "
    "is missing is the other half of the scope, not the reading."
)
SILENT = "answered and returned nothing " + TAIL
FAILED = "did not answer us " + TAIL

ARXIV, OPENALEX = "collect.arxiv", "collect.openalex"

# Committed rows with `collect.arxiv` in both fields.
BOTH_DAYS = [date(2026, 9, 17), date(2026, 9, 20), date(2026, 10, 6)]
# Written before 1L: failure and silence cannot be told apart, so it stays silence.
PRE_1L_DAYS = [date(2026, 9, 7), date(2026, 9, 12), date(2026, 9, 13)]

DAY = date(2026, 11, 3)


def _use_real_day(repo: Path, d: date) -> None:
    for sub in ("runs_log", "issues"):
        target = repo / "content" / sub
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(REAL_CONTENT / sub / f"{d}.json", target / f"{d}.json")


def _make_day(silent: list[str], failed: list[str], d: date = DAY) -> None:
    from pipeline import store

    store.save_issue(Issue(
        date=d,
        headline=Headline(present=True, line="a line about the day",
                          work_key="doi:10.1016/x1"),
        scan_meta=ScanMeta(arxiv_categories=7, journals=96,
                           candidates_scanned=351, items_published=1),
        items=["doi:10.1016/x1"],
    ))
    record(Outcome(date=d, status=PUBLISHED, candidates=211, published=1,
                   silent_sources=silent, failed_sources=failed))


def _visible(page: str) -> str:
    """What a reader reads: no stylesheet, no tags, whitespace collapsed."""
    page = re.sub(r"<style>.*?</style>", " ", page, flags=re.S)
    return " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def _editions(d: date) -> dict[str, str]:
    """The page and the plain text, both as running text."""
    from pipeline import store
    from pipeline.render.plaintext import render_text
    from pipeline.render.preview import render_issue

    issue = store.load_issue(d)
    return {
        "html": _visible(render_issue(issue, [], [])),
        "text": " ".join(render_text(issue, [], []).split()),
    }


@pytest.mark.parametrize("d", BOTH_DAYS, ids=str)
def test_a_committed_row_with_both_marks_gets_one_sentence(repo, d):
    """🔴 Failure wins. Two sentences here would contradict each other."""
    _use_real_day(repo, d)
    row = json.loads((repo / "content/runs_log" / f"{d}.json").read_text("utf-8"))
    assert ARXIV in row["silent_sources"] and ARXIV in row["failed_sources"]

    for edition, text in _editions(d).items():
        assert text.count(f"arXiv {FAILED}") == 1, edition
        assert "answered and returned nothing" not in text, edition
        assert text.count("so this issue covers the rest") == 1, edition
        assert text.count("no arXiv") == 1, edition
        assert "arXiv categories" not in text, edition


@pytest.mark.parametrize("d", PRE_1L_DAYS, ids=str)
def test_a_row_from_before_1l_stays_silence(repo, d):
    _use_real_day(repo, d)
    for edition, text in _editions(d).items():
        assert text.count(f"arXiv {SILENT}") == 1, edition
        assert "did not answer us" not in text, edition


def test_a_row_written_after_the_fix_says_failed_and_keeps_the_mark(repo):
    """`failed_sources` alone — the shape every failed day has from now on.
    Without the display layer this page had no mark and claimed 7 categories."""
    _make_day(silent=[], failed=[ARXIV])
    for edition, text in _editions(DAY).items():
        assert text.count(f"arXiv {FAILED}") == 1, edition
        assert text.count("no arXiv") == 1, edition
        assert "answered and returned nothing" not in text, edition
        assert "arXiv categories" not in text, edition
        assert "96 journals" in text, edition


@pytest.mark.parametrize("silent,failed,said_silent,said_failed", [
    ([OPENALEX], [ARXIV], "OpenAlex", "arXiv"),
    ([ARXIV], [OPENALEX], "arXiv", "OpenAlex"),
    # And with the old double-write on top: still one sentence each.
    ([ARXIV, OPENALEX], [ARXIV], "OpenAlex", "arXiv"),
])
def test_two_reasons_on_one_day_are_two_sentences(
    repo, silent, failed, said_silent, said_failed
):
    _make_day(silent=silent, failed=failed)
    for edition, text in _editions(DAY).items():
        assert text.count(f"{said_silent} {SILENT}") == 1, edition
        assert text.count(f"{said_failed} {FAILED}") == 1, edition
        assert "arXiv and OpenAlex" not in text, edition
        assert "OpenAlex and arXiv" not in text, edition
        assert text.count("no arXiv") == text.count("no OpenAlex") == 1, edition


def test_an_ordinary_day_says_neither(repo):
    _make_day(silent=[], failed=[])
    for edition, text in _editions(DAY).items():
        assert "7 arXiv categories" in text, edition
        assert "no arXiv" not in text, edition
        assert "so this issue covers the rest" not in text, edition


def test_a_caller_that_passes_both_still_gets_one_sentence(repo):
    """The explicit arguments go through the same rule as the lookup."""
    from pipeline import store
    from pipeline.render.plaintext import render_text
    from pipeline.render.preview import render_issue

    _make_day(silent=[], failed=[])
    issue = store.load_issue(DAY)
    both = {"silent": ["arXiv"], "failed": ["arXiv"]}
    for text in (
        _visible(render_issue(issue, [], [], **both)),
        " ".join(render_text(issue, [], [], **both).split()),
    ):
        assert text.count(f"arXiv {FAILED}") == 1
        assert "answered and returned nothing" not in text


def test_the_live_preview_says_it_before_the_row_exists(repo):
    """`stage_preview` runs before `record()`, so it reports what the run
    measured. Both files it writes are read, and there is no row to fall back
    on."""
    from pipeline import store
    from pipeline.metrics import Run
    from pipeline.outcome import load_log
    from pipeline.run_stages import stage_preview

    _make_day(silent=[], failed=[])
    (repo / "content/runs_log" / f"{DAY}.json").unlink()
    issue = store.load_issue(DAY)
    issue.covers_from, issue.covers_to = date(2026, 10, 27), date(2026, 11, 2)
    store.save_issue(issue)

    run = Run.for_date(DAY)
    run.metrics.stages.update({ARXIV: "OK", OPENALEX: "OK", "collect": "OK"})
    run.observe_source(ARXIV, failed_all=True, http_status=406)
    run.count("openalex_fetched", 9)
    assert load_log(DAY) is None

    stage_preview(run, DAY)
    for name in ("preview.html", "email.html"):
        text = _visible((run.dir / name).read_text(encoding="utf-8"))
        assert text.count(f"arXiv {FAILED}") == 1, name
        assert "answered and returned nothing" not in text, name
        assert "arXiv categories" not in text, name


def test_the_site_build_and_the_single_page_agree(repo, tmp_path):
    """The whole-archive table and the one-date lookup, on every shape."""
    from pipeline.render.site import build_issue_pages

    _use_real_day(repo, date(2026, 10, 6))
    _use_real_day(repo, date(2026, 9, 7))
    _make_day(silent=[OPENALEX], failed=[ARXIV])
    pages = {p.stem: _visible(p.read_text(encoding="utf-8"))
             for p in build_issue_pages(tmp_path / "issues")}

    assert pages["2026-10-06"].count(f"arXiv {FAILED}") == 1
    assert "answered and returned nothing" not in pages["2026-10-06"]
    assert pages["2026-09-07"].count(f"arXiv {SILENT}") == 1
    assert "did not answer us" not in pages["2026-09-07"]
    assert pages[str(DAY)].count(f"arXiv {FAILED}") == 1
    assert pages[str(DAY)].count(f"OpenAlex {SILENT}") == 1


def test_the_archive_bar_keeps_its_note_on_a_failed_day(repo):
    """The bar's label is a mark, not a reason: `no arXiv` for either, once."""
    from pipeline.render.site import archive_rows, spark_bars

    _use_real_day(repo, date(2026, 10, 6))
    _make_day(silent=[OPENALEX], failed=[ARXIV])
    bars = {b["date"]: b["label"] for b in spark_bars(archive_rows())}
    assert bars["2026-10-06"].count("no arXiv") == 1
    assert bars[str(DAY)].count("no arXiv") == 1
    assert bars[str(DAY)].count("no OpenAlex") == 1


def test_the_api_carries_two_fields_and_a_source_is_in_one(repo, tmp_path):
    from pipeline.outcome import NOT_PUBLISHED
    from pipeline.render.api import build_api

    _use_real_day(repo, date(2026, 10, 6))
    _use_real_day(repo, date(2026, 9, 7))
    _make_day(silent=[], failed=[])
    gone = date(2026, 11, 4)
    record(Outcome(date=gone, status=NOT_PUBLISHED, failed_sources=[ARXIV],
                   reasons=["nobody answered"]))
    build_api(tmp_path / "api")

    index = json.loads((tmp_path / "api/index.json").read_text("utf-8"))
    catalogue = {r["date"]: r for r in index["issues"]}
    for key, silent, failed in (
        ("2026-10-06", [], ["arXiv"]),
        ("2026-09-07", ["arXiv"], []),
        (str(DAY), [], []),
    ):
        body = json.loads((tmp_path / f"api/issues/{key}.json").read_text("utf-8"))
        for doc in (body, catalogue[key]):
            assert doc["silent_sources"] == silent, key
            assert doc["failed_sources"] == failed, key
    # No issue: `withheld` carries the reason, and both lists stay empty.
    assert catalogue[str(gone)]["silent_sources"] == []
    assert catalogue[str(gone)]["failed_sources"] == []


def test_the_api_page_documents_the_line_between_them(repo):
    from pipeline.render.site import API_FIELDS

    documented = dict(API_FIELDS)
    assert "did not answer" in documented["failed_sources"]
    assert "`failed_sources`" in documented["silent_sources"]
