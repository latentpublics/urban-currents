"""What a day's run concluded, and what earns the right to say "quiet" (X3).

**A failed day is not a quiet day.** This module exists for that one sentence.

The service's only real asset is that when it says a day was quiet, it looked.
"Quiet days are declared, not padded" is a claim about *having seen*, and an
issue written on a day when OpenAlex returned 500s says we saw nothing and
therefore there was nothing — which is the same shape of lie as inventing a
paper, told with a straight face.

Phase 0h produced exactly that file. `content/issues/2026-08-14.json`: zero
items, `quiet_day: true`, `candidates_scanned: 0`. Nothing in the data
distinguishes it from a genuinely thin Tuesday. It now lives in
`content/_retired/` as the marker for where this changed.

Three outcomes, and the middle one has to be earned:

| outcome | meaning | issue file | email |
|---|---|---|---|
| `published` | we looked, and there was something | written | sent |
| `quiet` | **we looked**, and there was almost nothing | written | sent |
| `not_published` | **we did not look** | none | none, alert instead |

## What proves we looked

A `quiet` claim requires all of:

1. **Every required source finished successfully.** Not "did not raise" —
   finished, with the stage recording OK. A source that was skipped for a
   missing key has not looked either.
2. **A candidate population was actually counted**, even if the count is 0.
   Counting zero and failing to count are different facts and the difference is
   the whole point of this module.
3. **No stage failed**, including the ones after collection. A day summarised
   half way is not a quiet day, it is an incomplete one.
4. **The budget held.** A run stopped by the spend cap saw only part of the day,
   so what it did not see is unknown rather than absent.

Anything short of that is `not_published`, which writes no issue, sends no
email, and leaves a row in `content/runs_log/` saying which of the four failed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from . import paths
from .metrics import Run, utcnow

PUBLISHED = "published"
QUIET = "quiet"
NOT_PUBLISHED = "not_published"

# A fourth state, and it is not a fourth verdict (hotfix 2, H5-2).
#
# `not_published` is a conclusion the pipeline reached: it looked, something was
# wrong, it said so. `interrupted` means **no conclusion was reached at all** —
# the process was killed before it could decide. CI hitting `timeout-minutes`
# produced exactly this and recorded nothing, so the day was missing from
# `runs_log` entirely and looked identical to a day the schedule never fired on.
#
# Kept apart from `not_published` because the remedy differs. A `not_published`
# day is retried and usually succeeds. An `interrupted` day says the run does
# not fit in the time it was given, and retrying it unchanged will do the same
# thing again.
INTERRUPTED = "interrupted"

# The verdicts `uc catch-up` will ask about again. `interrupted` is in here
# even though the comment above says retrying it unchanged will do the same
# thing again — that is true of a day whose run genuinely does not fit in the
# time given, and false of the far commoner case the row actually covers, a
# runner that vanished. Nothing retried these at all until the 08-26 batch, and
# an unretried day is a permanent gap; a retried day that fails again writes a
# row saying so, which is strictly more than silence.
RETRYABLE = frozenset({NOT_PUBLISHED, INTERRUPTED})

# Sources that must answer before a day can be called quiet. Both, because the
# issue claims a scope — "what appeared in urban data science today" — and half
# that scope is a different claim.
REQUIRED_SOURCES = ("collect.arxiv", "collect.openalex")

# The count each source writes when it succeeds. Used to catch the failure that
# reports success: a source that finishes OK and contributes nothing.
SOURCE_COUNTS = {"collect.arxiv": "arxiv_fetched", "collect.openalex": "openalex_fetched"}

# What a reader is called to call these (1E, A). `collect.arxiv` is a stage
# name; it belongs in the log and nowhere near a page. One map, so the issue
# page, the archive row and the API cannot spell the same source three ways.
SOURCE_LABELS = {"collect.arxiv": "arXiv", "collect.openalex": "OpenAlex"}


def source_label(stage: str) -> str:
    return SOURCE_LABELS.get(stage, stage)

# ★ Stages whose absence makes the day unpublishable (phase 0U, U1).
#
# `looked()` only ever inspected `FAILED`, and `StageSkipped` is a *different*
# outcome by design: `skips.py` draws the line at "a stage that cannot run for a
# reason that is not a failure — no key, no model". That line is right, and it
# had a hole in it. When the LLM is unavailable the summarize stage returns
# `SKIPPED`, no reason is added, the verdict is `published`, and the issue goes
# out with every card reading **"Summary pending review."**
#
# So the distinction is not skipped-versus-failed; it is **which stage**. Some
# stages are optional by nature and some are the product.
#
#   `summarize`  Required. A digest of unread summaries is not this product.
#                It is the single thing a reader is here for.
#   `classify`   Required. Without it the arXiv path has no score, so the
#                floor cannot be applied and "what appeared" becomes "what we
#                happened to fetch".
#   `select`     Required. Without it nothing decided what the issue contains,
#                and U4 shows what fills the gap: the whole candidate pool.
#   `issue`      Required. It is the artefact.
#
# Deliberately **not** required, and each for a stated reason:
#
#   `enrich.springer`  A key nobody has is the normal state, not a fault.
#   `link` / `extract` Overlay tags enrich a card and no card depends on them.
#   `synthesis`        Already designed to be absent; silence is a finding.
#   `canon`            0T's chore. It must never decide a day (D223).
#   `preview`          Rendering, downstream of the verdict.
#
# `PARTIAL` is not refused. A day where some items got summaries is a day worth
# publishing — the rule is about a stage that produced *nothing*.
#
# ★ The list is split by **when it can be asked** (phase 0V, V1).
#
# 0U put all four in one tuple and `uc daily` then refused every day, on every
# date, because the verdict is reached *before* the issue is written — so
# `issue` had no status yet and "issue did not run" was true by construction.
# The judgement that `issue` is required was right; the error was asking about
# it at a point where the answer could only be no. 0U's own report excluded
# `preview` with the sentence that should have excluded it: a verdict that
# takes its own downstream as a condition is a circle.
#
# So there are two moments, and they answer different questions:
#
#   PRE_ISSUE_STAGES  "may this day be turned into an issue at all?"  Asked
#                     before `stage_issue` runs, which is what keeps X7's
#                     ordering — the verdict precedes the artefact, and
#                     `record()` still precedes any delivery.
#   REQUIRED_STAGES   "did the day end up published?"  Asked after, when the
#                     artefact either exists or does not, with the count the
#                     issue actually wrote.
PRE_ISSUE_STAGES = ("summarize", "classify", "select")
REQUIRED_STAGES = PRE_ISSUE_STAGES + ("issue",)


@dataclass
class Outcome:
    """One day's verdict, with the reasons that produced it."""

    date: date
    status: str
    reasons: list[str] = field(default_factory=list)
    failed_stages: list[str] = field(default_factory=list)
    # Recorded beside the failures because a required stage being skipped is
    # now a verdict-changing fact and the log has to show which one (U1).
    skipped_stages: list[str] = field(default_factory=list)
    candidates: Optional[int] = None
    published: int = 0
    attempts: int = 1
    spend_usd: float = 0.0
    # ★ 1Q, Q3. Since 1Q, never holds a source that is also in `failed_sources`.
    # Rows written from 1L to 1Q (2026-09-15..10-06) could: on 09-17..27 and
    # 10-06 `collect.arxiv` is in both. Those rows are not rewritten — the value
    # that should have been recorded is not invented after the fact — so a
    # reader of an old row reads `failed_sources` first, and a source there is
    # a failure whatever this list says.
    silent_sources: list[str] = field(default_factory=list)
    # ★ 1L. Facts about what the sources did, recorded beside the verdict and
    # never consulted by it.
    #
    # `failed_sources` is **not** `silent_sources` and must never be folded into
    # it. Silence is "the stage reported OK and the count was zero"; failure is
    # "every request we made died". They looked identical in the log until now,
    # which is how a dead arXiv window got written down as a quiet arXiv day.
    #
    # 🔴 Neither changes `status`. A day arXiv failed still publishes its journal
    # papers — see L0 and `silent_sources` below. What changes is what we know.
    failed_sources: list[str] = field(default_factory=list)
    source_failures: dict[str, list[str]] = field(default_factory=dict)
    source_observations: dict[str, Any] = field(default_factory=dict)
    # ★ 1L, L5. Computed in `run_stages.stage_select` since 0L and thrown away
    # with `runs/` ever since. `None` means **this row predates 1L or select
    # never ran** — it does not mean zero, and reading it as zero would recreate
    # the ambiguity this field exists to remove.
    held_withheld: Optional[int] = None
    held_near_miss: Optional[int] = None
    # ★ Whether the day had a headline (phase 0U, U5).
    #
    # `status` and this are **two different facts** and were being written into
    # one field. `decide()` grants `quiet` for "published nothing"; `daily.py`
    # then overwrote it with `issue.quiet_day`, which means "nothing cleared the
    # headline threshold". 2026-08-09 is the proof: `"published": 11` and
    # `"status": "quiet"` in the same row — eleven papers on a day the log calls
    # silent. That value feeds `uc weekly`, `uc status` and the archive strip.
    #
    # The headline fact is not discarded; `quiet_day` is what the renderer keys
    # off and it is real. It just stops pretending to be the verdict.
    headline_present: Optional[bool] = None

    @property
    def writes_issue(self) -> bool:
        return self.status in (PUBLISHED, QUIET)

    @property
    def sends_email(self) -> bool:
        return self.status in (PUBLISHED, QUIET)

    def as_dict(self) -> dict[str, Any]:
        return {
            "date": str(self.date),
            "status": self.status,
            "reasons": self.reasons,
            "failed_stages": self.failed_stages,
            "skipped_stages": self.skipped_stages,
            "candidates": self.candidates,
            "published": self.published,
            "attempts": self.attempts,
            "spend_usd": round(self.spend_usd, 6),
            "silent_sources": self.silent_sources,
            "failed_sources": self.failed_sources,
            "source_failures": self.source_failures,
            "source_observations": self.source_observations,
            "held_withheld": self.held_withheld,
            "held_near_miss": self.held_near_miss,
            "headline_present": self.headline_present,
            "recorded_at": utcnow().isoformat(),
        }


def looked(
    run: Run,
    required: tuple[str, ...] = REQUIRED_SOURCES,
    stages: tuple[str, ...] = REQUIRED_STAGES,
) -> tuple[bool, list[str]]:
    """Did this run actually observe the day? Returns (verdict, reasons against).

    Deliberately strict and deliberately explicit: every reason it says no is a
    sentence a human can check against the run's own metrics.

    `stages` is which of the required stages to insist on **at this point in
    the run** (0V, V1). It defaults to all of them, which is right for
    `uc run` and for the second verdict in `uc daily`; the first verdict passes
    `PRE_ISSUE_STAGES`, because asking about the artefact before writing it can
    only ever answer no.
    """
    reasons: list[str] = []
    # `ran`, not `stages`: the parameter carries what to insist on and this
    # carries what happened. They were both called `stages` for ten minutes in
    # 0V and the local silently won, so the loop below walked every stage the
    # run had — which is how `link was skipped` briefly became a reason to
    # refuse a day.
    ran = run.metrics.stages

    for source in required:
        status = ran.get(source)
        if status is None:
            reasons.append(f"{source} did not run")
        elif status not in ("OK",):
            reasons.append(f"{source} finished {status}")

    collect = ran.get("collect")
    if collect == "EMPTY":
        # The collect stage says EMPTY when it got zero candidates. That is not
        # by itself a failure — but it is the exact case where "quiet" and
        # "blind" look alike, so it is only allowed through when every required
        # source above reported OK.
        if reasons:
            reasons.append("collect returned nothing and a source had failed")
    elif collect != "OK":
        reasons.append(f"collect finished {collect or 'not at all'}")

    failed = [name for name, status in ran.items() if status == "FAILED"]
    if failed:
        reasons.append(f"stages failed: {', '.join(sorted(failed))}")

    # A required stage that did not run at all, or ran and produced nothing, is
    # as disqualifying as one that raised. See `REQUIRED_STAGES`.
    for stage in stages:
        status = ran.get(stage)
        if status is None:
            reasons.append(f"{stage} did not run")
        elif status == "SKIPPED":
            reasons.append(
                f"{stage} was skipped, and an issue without it is not the "
                f"product — check that the keys and model it needs are present"
            )
        elif status == "DEGRADED":
            # A stage that ran on a substitute for the thing it needs. Today
            # that is `classify` on the keyword heuristic (0X, X1); the run's
            # own errors carry the reason.
            reasons.append(
                f"{stage} ran degraded — see the run's errors for what it "
                f"substituted and why"
            )

    if getattr(run.metrics, "budget_exceeded", False):
        reasons.append("the daily LLM budget stopped the run part-way")

    return (not reasons), reasons


def silent_sources(run: Run, window_days: int = 1) -> list[str]:
    """Sources that reported OK and returned nothing anyway.

    The failure that reports success. A run covering a week fetched zero arXiv
    items with every stage green, because the window sat inside arXiv's indexing
    lag — a whole half of our declared scope missing, and nothing in the data
    saying so. Over a single day zero is ordinary; over a window it is evidence
    that the window is wrong, that the source is down, or that our query is.

    This does **not** change the verdict. Journal items collected on a day arXiv
    was unreachable are real papers, and withholding them would trade a partial
    issue for none. But it is recorded on every run, so the next time a source
    goes quiet it is a line in the log rather than a slow drift nobody notices.
    """
    if window_days < 2:
        return []

    # ★ 1Q, Q3. A source that failed every request is blindness, not silence,
    # and is reported in `failed_sources` instead — never in both.
    #
    # The stage check below meant to do this and stopped being able to in 1L:
    # L0 keeps a dead collector's stage OK on purpose, so the check passes and
    # the source was written into both fields (2026-09-17..27 and 10-06 in
    # `content/runs_log/`; those rows are left as they were written). The
    # intent of the old comment was right; where failure is recorded moved.
    blind = set(failed_sources(run))
    out = []
    for source in REQUIRED_SOURCES:
        if source in blind:
            continue
        if run.metrics.stages.get(source) != "OK":
            continue  # a stage that did not finish OK is not silence either
        field = SOURCE_COUNTS.get(source)
        if field and not int(getattr(run.metrics.counts, field, 0) or 0):
            out.append(source)
    return out


def failed_sources(run: Run) -> list[str]:
    """Sources whose every request died, so their zero is blindness not silence.

    ★ 1L, L1. Read from `metrics.source_observations[...]["failed_all"]`, which
    the collector sets — **not** from `stages`, which stays OK on purpose (L0).

    The distinction this draws is the one `silent_sources` could not: that
    function excluded a source whose stage is not OK, reasoning that a failure
    is "already counted as a failure". For arXiv it never was. (Until 1Q it
    still was not: `silent_sources` kept reading the stage, so a failed source
    landed in both lists. It now excludes this list instead.) A dead window
    makes `collect()` return `[]` with the stage still OK, so the day was filed
    as silence — the source politely having nothing — when in fact we were
    blind. 2026-09-07, 09-12 and 09-13 are all recorded that way and cannot now
    be told apart.
    """
    out = []
    for source, obs in (run.metrics.source_observations or {}).items():
        if isinstance(obs, dict) and obs.get("failed_all"):
            out.append(source)
    return sorted(out)


def held_counts(run: Run) -> tuple[Optional[int], Optional[int]]:
    """The day's held tallies, or `(None, None)` when select never ran.

    ★ 1L, L5. `None` is load-bearing. A day that selected nothing and a day that
    never reached selection are different facts, and filling the second with 0
    is precisely the measured-zero-versus-could-not-measure mistake this
    project keeps making — most recently in `content/held/`, where an absent
    file meant three different things (1J §3-1).
    """
    counts = run.metrics.counts
    withheld = getattr(counts, "held_withheld", None)
    near_miss = getattr(counts, "held_near_miss", None)
    return (
        None if withheld is None else int(withheld),
        None if near_miss is None else int(near_miss),
    )


def decide(
    run: Run,
    d: date,
    published_count: int,
    budget_exceeded: bool = False,
    window_days: int = 1,
    stages: tuple[str, ...] = REQUIRED_STAGES,
) -> Outcome:
    """The day's verdict. The only place `quiet` can be granted.

    `published_count` must be **what was actually published**, not what was
    selected. The two differ every day: the window is seven days wide and the
    issue drops anything that already appeared on an earlier date, so a day
    with a full selection and nothing new is a quiet day (0V, V3). Passing the
    selection here is how `published: 0, status: "published"` was written — the
    exact mirror of the row U5 corrected.
    """
    if budget_exceeded:
        setattr(run.metrics, "budget_exceeded", True)

    ok, reasons = looked(run, stages=stages)
    silent = silent_sources(run, window_days)
    if silent:
        # Loud in the log, and loud in the run's own errors, but not a veto —
        # see `silent_sources` for why the verdict is left alone.
        run.error(
            f"outcome: {', '.join(silent)} reported OK and returned nothing over "
            f"a {window_days}-day window"
        )
    counts = run.metrics.counts
    candidates = None
    if ok or run.metrics.stages.get("collect") in ("OK", "EMPTY"):
        candidates = int(getattr(counts, "arxiv_candidates", 0) or 0) + int(
            getattr(counts, "journal_candidates", 0) or 0
        )

    failed = sorted(n for n, s in run.metrics.stages.items() if s == "FAILED")
    skipped = sorted(n for n, s in run.metrics.stages.items() if s == "SKIPPED")

    # ★ 1L. Read, never consulted. `ok` was decided above by `looked()` and
    # nothing below this line may change it — that is L0, and the regression
    # test for it asserts a failed arXiv day still publishes.
    blind = failed_sources(run)
    if blind:
        run.error(
            f"outcome: {', '.join(blind)} failed every request and returned "
            f"nothing — recorded as a failure, not as silence; the day is "
            f"published on whatever the other sources found"
        )
    withheld_n, near_miss_n = held_counts(run)
    extra = {
        "failed_sources": blind,
        "source_failures": dict(run.metrics.source_failures or {}),
        "source_observations": dict(run.metrics.source_observations or {}),
        "held_withheld": withheld_n,
        "held_near_miss": near_miss_n,
    }

    if not ok:
        return Outcome(
            date=d,
            status=NOT_PUBLISHED,
            reasons=reasons,
            failed_stages=failed,
            skipped_stages=skipped,
            candidates=candidates,
            published=0,
            spend_usd=float(run.metrics.cost.total_usd or 0.0),
            silent_sources=silent,
            **extra,
        )

    status = PUBLISHED if published_count else QUIET
    return Outcome(
        date=d,
        status=status,
        reasons=["nothing cleared the bar"] if status == QUIET else [],
        failed_stages=[],
        skipped_stages=skipped,
        candidates=candidates,
        published=published_count,
        spend_usd=float(run.metrics.cost.total_usd or 0.0),
        silent_sources=silent,
        **extra,
    )


# --------------------------------------------------------------------------
# The log of days with no issue
# --------------------------------------------------------------------------


def log_dir() -> Path:
    return paths.CONTENT / "runs_log"


def log_path(d: date) -> Path:
    return log_dir() / f"{d}.json"


def record(outcome: Outcome) -> Path:
    """Every outcome is logged, including the successful ones.

    Logging only failures would make the log's own silence ambiguous — the same
    ambiguity this module exists to remove one level up.
    """
    log_dir().mkdir(parents=True, exist_ok=True)
    path = log_path(outcome.date)

    previous = None
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = None
    if previous:
        outcome.attempts = int(previous.get("attempts", 1)) + 1

    path.write_text(
        json.dumps(outcome.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def load_log(d: date) -> Optional[dict]:
    path = log_path(d)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def all_logs() -> list[dict]:
    if not log_dir().exists():
        return []
    out = []
    for path in sorted(log_dir().glob("*.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return out


def unpublished_dates(limit: Optional[int] = None) -> list[dict]:
    """Days we could not see, newest first.

    A reporting view, not the catch-up queue — `daily.catch_up` walks the
    calendar instead, because this list can only contain days that got as far
    as writing a row.
    """
    rows = [r for r in all_logs() if r.get("status") == NOT_PUBLISHED]
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:limit] if limit else rows


def silent_by_date() -> dict[str, list[str]]:
    """Every logged day's silent sources, as **display labels**, in one pass.

    The whole archive at once, for the same reason 1B computes `tag shift` that
    way: the site builds 84 issue pages and re-reading `content/runs_log/` once
    per page would be 84 walks of the same directory for a fact that fits in a
    dict.
    """
    return {row["date"]: _silent_labels(row) for row in all_logs()}


def failed_by_date() -> dict[str, list[str]]:
    """Every logged day's failed sources, as display labels (issue #2).

    `silent_by_date`'s twin, for the other reason a source is missing."""
    return {row["date"]: _failed_labels(row) for row in all_logs()}


def _failed_labels(row: dict) -> list[str]:
    return [source_label(s) for s in (row.get("failed_sources") or [])]


def _silent_labels(row: dict) -> list[str]:
    """The row's silent sources, minus any it also records as failed.

    ★ **Failure wins (issue #2).** From 1L until issue #2 reached production a
    failed source was written into both fields, and those rows are never
    rewritten. Reading the fields independently would print *"answered and
    returned nothing"* and *"did not answer us"* about one source on one page.
    Resolved here, where every reader-facing surface gets its answer, rather
    than in each renderer.
    """
    failed = row.get("failed_sources") or []
    return [
        source_label(s) for s in (row.get("silent_sources") or []) if s not in failed
    ]


def silent_for(d: date, table: Optional[dict[str, list[str]]] = None) -> list[str]:
    """Which required sources answered with nothing on `d` — the one rule (1E, A).

    **Derived from `content/runs_log/`, never from the issue file**, the same
    relationship 1B established for `tag shift` and D322 for the published
    count. A source going quiet is a fact about the *run*, not about the
    artefact it produced, and the run log is where the run's facts live. No
    issue file has ever carried it, so there is no stored value to fall back
    to and deliberately none is added: a second home for this number is the
    next bug, not a safety net.

    `table` is the batch form's answer for the same date. Both callers converge
    here so a single page and a whole-site build cannot disagree.

    **An empty list is not the same as no answer.** A date with no run-log row
    returns `[]` here, and every such date in the archive today is a backfilled
    one — five of them — where silence is not merely unrecorded but
    *unmeasurable*: `silent_sources()` needs a window of two days or more, and
    a backfill reads one. Those days already say `filled in later`, which is
    the honest mark for "nobody was watching"; adding a second mark that could
    only ever be blank would say less, not more.

    A source the row also records as failed is not here: see `_silent_labels`.
    """
    if table is not None:
        return list(table.get(str(d), []))
    row = load_log(d)
    return _silent_labels(row) if row else []


def failed_for(d: date, table: Optional[dict[str, list[str]]] = None) -> list[str]:
    """Which sources failed every request on `d` (issue #2).

    The same rule as `silent_for` in every respect — derived from the run log,
    one answer for the single page and the whole-site build — about the other
    fact. An empty list means "no failure recorded": rows from before 1L have
    no such field, and 2026-09-07, 09-12 and 09-13 stay silence because nothing
    on disk can say otherwise.
    """
    if table is not None:
        return list(table.get(str(d), []))
    row = load_log(d)
    return _failed_labels(row) if row else []


def silent_streak(source: str, upto: date, limit: int = 60) -> int:
    """How many days in a row ending at `upto` this source returned nothing.

    Counted over days that have a row. A day with no row breaks the streak,
    because "we did not look" is not evidence of silence — the distinction this
    whole module is about.
    """
    logs = {row["date"]: row for row in all_logs()}
    streak = 0
    day = upto
    for _ in range(limit):
        row = logs.get(str(day))
        if not row or source not in (row.get("silent_sources") or []):
            break
        streak += 1
        day -= timedelta(days=1)
    return streak


def failed_streak(source: str, upto: date, limit: int = 60) -> int:
    """How many days in a row ending at `upto` every request to `source` died.

    ★ 1N, N3. The sibling of `silent_streak`, over `failed_sources` instead of
    `silent_sources` — blindness rather than silence, the distinction 1L drew.
    The same rules: a day whose row does not name the source resets the count
    (it was seen working), and a day with no row at all breaks it too, because
    a day we did not run says nothing either way.

    Read only; nothing here feeds `decide()`. The verdict for a day with arXiv
    dead is still `published` on its journal papers.
    """
    logs = {row["date"]: row for row in all_logs()}
    streak = 0
    day = upto
    for _ in range(limit):
        row = logs.get(str(day))
        if not row or source not in (row.get("failed_sources") or []):
            break
        streak += 1
        day -= timedelta(days=1)
    return streak


# --------------------------------------------------------------------------
# Days we did not see a source at all (issue #1)
# --------------------------------------------------------------------------

# Why a day shows up in an unseen streak. Three values, because a day can carry
# both marks at once and the mail has to be able to say so.
#
# `content/runs_log/2026-10-06.json` is the proof that `UNSEEN_BOTH` is a real
# state and not a defensive branch: `collect.arxiv` is in `silent_sources` and
# in `failed_sources` on that row. It is there because `silent_sources()` used
# to check only `stages`, and L0 froze the stage at OK however badly a source
# failed. Issue #2 fixed that for rows written since; the older rows keep both
# marks and are not rewritten, so the state stays reachable. The alert does not
# depend on which of the two fields a day happens to land in.
UNSEEN_SILENT = "silent"
UNSEEN_FAILED = "failed"
UNSEEN_BOTH = "both"

# What each reason is called in a sentence a person reads.
UNSEEN_REASON_TEXT = {
    UNSEEN_SILENT: "finished OK and returned nothing",
    UNSEEN_FAILED: "every request failed",
    UNSEEN_BOTH: "every request failed, and the day was recorded as silent too",
}


def unseen_reason(row: dict, source: str) -> Optional[str]:
    """Why `row` did not see `source`, or `None` if it did.

    Reads the two recorded facts and never the stage, for the reason L0 gives:
    the stage stays OK however badly a source failed, so it cannot tell these
    apart. `failed_sources` and `silent_sources` can.
    """
    silent = source in (row.get("silent_sources") or [])
    failed = source in (row.get("failed_sources") or [])
    if silent and failed:
        return UNSEEN_BOTH
    if failed:
        return UNSEEN_FAILED
    if silent:
        return UNSEEN_SILENT
    return None


def unseen_days(
    source: str, upto: date, limit: int = 60
) -> list[tuple[date, str]]:
    """The run of consecutive days ending at `upto` on which we did not see
    `source`, oldest first, each with why.

    **Silence and failure are one streak and two reasons.** `silent_streak` and
    `failed_streak` each count one of them, and a source that is silent on
    Monday, refused on Tuesday and silent again on Wednesday has been invisible
    for three days while neither of those counts past one. Three days of not
    seeing a required source is a state whichever way round the reasons fell,
    and that is what gets a person mailed.

    The same two rules as its two siblings, and for the same reasons: a day
    whose row names the source in neither list ends the run (it was seen
    working), and a day with no row at all ends it too, because a day we did
    not run is not evidence of anything.

    Returns the reasons alongside the days so the one walk serves both the
    count and the mail body. The alternative — a length here and a second walk
    in `notify` to find out what the days were — is two implementations of
    "which days", which is how they drift.
    """
    logs = {row["date"]: row for row in all_logs()}
    out: list[tuple[date, str]] = []
    day = upto
    for _ in range(limit):
        row = logs.get(str(day))
        reason = unseen_reason(row, source) if row else None
        if reason is None:
            break
        out.append((day, reason))
        day -= timedelta(days=1)
    out.reverse()
    return out


def unseen_streak(source: str, upto: date, limit: int = 60) -> int:
    """How many days in a row ending at `upto` we did not see `source` —
    silent or failed, counted together. See `unseen_days`."""
    return len(unseen_days(source, upto, limit))


def logged_dates() -> set[str]:
    """Every date `content/runs_log/` has a row for, whatever it says."""
    return {r["date"] for r in all_logs() if "date" in r}


def missing_dates(start: date, end: date) -> list[date]:
    """Days in `[start, end]` with **no run-log row at all** — the gaps.

    Every other alarm in this repository reads a row and judges it. This one
    reads the calendar and notices where a row is not, which is the only way to
    see 2026-08-26: a day whose run happened, published under the wrong date,
    and left nothing behind saying it had ever been due. The deadman's freshness
    check cannot see it either — the newest row was *newer* than it should have
    been, so the archive looked healthier than it was. A gap is invisible to any
    check that only asks how recent the last entry is.
    """
    have = logged_dates()
    out: list[date] = []
    d = start
    while d <= end:
        if d.isoformat() not in have:
            out.append(d)
        d += timedelta(days=1)
    return out


def record_interrupted(d: date, reason: str) -> Path:
    """Write the row a killed run could not write itself.

    Called by the workflow's `always()` step when no row exists for the day.
    Deliberately dumb — it takes no measurements and reaches no verdict, because
    by definition nobody knows what happened. It asserts one fact: **something
    started and never finished**, which is strictly more than the silence it
    replaces.

    Never overwrites. If the pipeline did manage to record a verdict, that
    verdict is better than this one and stands.
    """
    existing = load_log(d)
    if existing:
        return log_path(d)

    return record(
        Outcome(
            date=d,
            status=INTERRUPTED,
            reasons=[reason],
            candidates=None,
            published=0,
        )
    )


def interrupted_dates(limit: Optional[int] = None) -> list[dict]:
    rows = [r for r in all_logs() if r.get("status") == INTERRUPTED]
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:limit] if limit else rows
