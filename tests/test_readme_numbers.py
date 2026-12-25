"""README.md must say what examples/limits.py works out, and the script must add up."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))
import limits  # noqa: E402

from benchmark import generate  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    return limits.run_all()


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_says_what_the_script_says(rows, readme):
    assert limits.readme_with(rows, readme) == readme, "run: python examples/limits.py --write"


def test_one_changed_digit_is_noticed(rows, readme):
    inside = re.search(r"<!-- limits:language -->.*?(\d+)%", readme, re.DOTALL)
    at = inside.start(1)
    wrong = readme[:at] + str((int(readme[at]) + 1) % 10) + readme[at + 1:]
    assert wrong != readme
    assert limits.readme_with(rows, wrong) != wrong


def test_a_missing_place_is_noticed(rows, readme):
    with pytest.raises(SystemExit):
        limits.readme_with(rows, readme.replace("<!-- limits:scans -->", ""))


def test_shares_against_a_plain_count(rows, readme):
    """The same numbers again, counted by hand and without the scorer."""
    assert len(rows) == 1500 and {r["seed"] for r in rows} == set(limits.SEEDS)
    for system in ("pdf", "scan", "own"):
        for language in ("en", "de", "es", "fr"):
            per_seed = []
            for seed in limits.SEEDS:
                stopped = alarms = wrong = right = 0
                for r in rows:
                    if r["seed"] == seed and r["language"] == language:
                        if r["wrong"]:
                            wrong, stopped = wrong + 1, stopped + r[system][0]
                        else:
                            right, alarms = right + 1, alarms + r[system][0]
                per_seed.append((stopped / wrong, alarms / right))
            tally = limits.Tally(rows)
            for i, what in enumerate(("caught", "false_alarms")):
                got = tally.share(system, what, lambda r: r["language"] == language)
                values = [p[i] for p in per_seed]
                assert got["mean"] == pytest.approx(sum(values) / 5)
                assert (got["low"], got["high"]) == (min(values), max(values))


def test_fixed_numbers_in_the_text(readme):
    assert f"{generate.N_CORRECT} are correct, and {generate.N_TRICKY} of those look odd" in readme
    assert f"{generate.N_WRONG} hold exactly one planted error, from {len(generate.ERRORS)} kinds" in readme
