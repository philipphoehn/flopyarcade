#!/usr/bin/env python3
"""Guard: the README coverage badge must describe the code on the branch.

The README badge is branch-agnostic, so it has no branch segment to go stale.
It is still only as fresh as Codecov's last measurement, and this repository
has already been burned once: the badge sat at 78% for 40 runs while the later
steps were skipped.

Measured on 2027-01-02 against main @ 87e135f:

* Codecov posted zero commit statuses and zero commit comments on the last
  eight commits on main. "Did Codecov post to GitHub?" therefore carries no
  signal for this repository and cannot serve as a health check.
* Codecov's repository record still names master, the branch that ceased to
  exist at the rename.
* The branch-agnostic badge renders 78% and Codecov's totals endpoint agrees
  (78.05% over 14243 lines), so the figure is real and not invented.
* But main's branch record carries updatestamp 2026-12-27 while main's head
  commit is dated 2027-01-02, and per-commit totals 404 for both commits. The
  badge is therefore not a measurement of the current tree.

This script fails when Codecov's record for the branch cannot be tied to the
commit under test: either it names a different head, or its coverage data is
older than --max-age-hours. It fails closed when the API is unreachable,
because an unverifiable badge is not a green badge.

The job is advisory. The protect-main ruleset requires only the job literally
named test, so this can report a true defect without blocking a merge.

Exit codes: 0 fresh, 1 stale, 2 unverifiable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

OWNER = "philipphoehn"
REPO = "flopyarcade"
SLUG = OWNER + "/" + REPO
CODECV = "https://api.codecov.io/api/v2/github/{}/repos/{}".format(OWNER, REPO)
GH = "https://api.github.com/repos/{}/commits".format(SLUG)

DEFAULT_BRANCH = "main"
# main moves daily; a two-day-old number is no longer a measurement of it.
MAX_AGE_HOURS = 48.0
RETRIES = 3
TIMEOUT = 40


class Unverifiable(RuntimeError):
    """The badge's number could not be tied to a measurement."""


def get_json(url):
    """Fetch and parse JSON, retrying transient failures before giving up."""
    last = "unknown error"
    for attempt in range(1, RETRIES + 1):
        request = urllib.request.Request(url, headers={
            "User-Agent": "flopyarcade-coverage-freshness-guard",
            "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            last = "http {} for {}".format(exc.code, url)
        except Exception as exc:
            last = "{}: {}".format(type(exc).__name__, exc)
        if attempt < RETRIES:
            time.sleep(2 * attempt)
    raise Unverifiable(last)


def parse_stamp(stamp):
    """Parse Codecov's ISO-8601 stamp, tolerating the trailing Z."""
    try:
        parsed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def evaluate(record, expect_sha, now, max_age_hours):
    """Pure verdict, so it can be tested without touching the network.

    Returns (exit_code, facts): 0 fresh, 1 stale, 2 unverifiable.
    """
    stamp = record.get("updatestamp")
    if not stamp:
        return 2, ["codecov returned no updatestamp for this branch",
                   "the badge number cannot be dated at all"]
    when = parse_stamp(stamp)
    if when is None:
        return 2, ["codecov updatestamp is not parsable: {}".format(stamp)]

    age_hours = (now - when).total_seconds() / 3600.0
    head = ((record.get("head_commit") or {}).get("commitid") or "")
    facts = [
        "codecov last wrote coverage for this branch at {} ({:.1f} h ago)".format(
            stamp, age_hours),
        "codecov's head for this branch = {}".format(head[:7] or "unknown"),
    ]

    short = (expect_sha or "")[:7]
    if short and head and head[:7] != short:
        facts.append("codecov names {} but the commit under test is {}".format(
            head[:7], short))
        facts.append("the badge is quoting a measurement of different code")
        return 1, facts
    if age_hours > max_age_hours:
        facts.append("codecov's record is {:.1f} h old, over the {:.1f} h bound".format(
            age_hours, max_age_hours))
        facts.append("the badge is green but is not a measurement of the current tree")
        return 1, facts
    facts.append("codecov's record for this branch is current")
    return 0, facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--expect-sha", default=None,
                        help="commit the badge must describe (default: branch head)")
    parser.add_argument("--max-age-hours", type=float, default=MAX_AGE_HOURS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        record = get_json(CODECV + "/branches/{}/".format(args.branch))
        expect_sha = args.expect_sha or get_json(
            GH + "/{}".format(args.branch)).get("sha") or ""
    except Unverifiable as exc:
        message = "codecov coverage record is unverifiable: {}".format(exc)
        if args.json:
            print(json.dumps({"exit": 2, "error": str(exc)}))
        else:
            print("::error::{}".format(message))
            print("UNVERIFIABLE coverage freshness (branch {})".format(args.branch))
        return 2

    code, facts = evaluate(record, expect_sha, datetime.now(timezone.utc),
                           args.max_age_hours)

    # Context, never a gate: these explain the badge, they do not decide.
    for label, url in (("codecov repo record", CODECV),
                       ("codecov totals", CODECV + "/totals/")):
        try:
            payload = get_json(url)
        except Unverifiable:
            continue
        if url.endswith("/totals/"):
            payload = payload.get("totals", {})
        for key in ("branch", "coverage", "lines"):
            if key in payload:
                facts.append("{}: {} = {}".format(label, key, payload[key]))

    verdict = {0: "OK", 1: "STALE", 2: "UNVERIFIABLE"}[code]
    if args.json:
        print(json.dumps({"exit": code, "verdict": verdict, "facts": facts}, indent=2))
        return code

    print("{} coverage freshness (branch {}, commit {})".format(
        verdict, args.branch, expect_sha[:7] or "unknown"))
    for line in facts:
        print("  {}".format(line))
    if code:
        print("::error::coverage badge is not backed by a measurement of {} @ {}".format(
            args.branch, expect_sha[:7] or "unknown"))
    return code


if __name__ == "__main__":
    sys.exit(main())
