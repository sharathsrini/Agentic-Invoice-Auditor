"""Work out every number in the README.

    python examples/limits.py            # print the tables
    python examples/limits.py --write    # put them into README.md
    python examples/limits.py --check    # fail if README.md says something else

It makes five sets of 300 invoices (seeds 1 to 5), runs the systems that need no
key, and fills the parts of the README between the ``limits`` markers. Text from
the scans comes from ``benchmark/recorded/``; see ``benchmark/ocr.py``. Cost and
time come from the recorded runs in ``benchmark/results/``, because time depends
on the machine.
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import logging
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark import read, render, rules  # noqa: E402
from benchmark.adapters import pipeline_checks_only_fields  # noqa: E402
from benchmark.dataset import REASONS, Answer  # noqa: E402
from benchmark.generate import erp_order, make_set  # noqa: E402
from benchmark.ocr import scan_text  # noqa: E402
from benchmark.score import score, spread  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
RESULTS = ROOT / "benchmark" / "results"
LANGUAGE = {"en": "English", "de": "German", "es": "Spanish", "fr": "French"}


# --------------------------------------------------------------- the runs
@lru_cache
def the_set(seed: int) -> dict:
    return make_set(seed)


def run_case(job: tuple[int, int]) -> dict:
    """All systems on one case, in memory."""
    import pdfplumber

    logging.disable(logging.WARNING)
    seed, i = job
    data = the_set(seed)
    case = data["cases"][i]
    order = rules.order_in_cents(erp_order(case["purchase_order"]))
    papers = {name: render.DRAW[name](case) for name in ("invoice", "delivery_note")}

    def from_pdf(pdf: bytes) -> str:
        with pdfplumber.open(io.BytesIO(pdf)) as doc:
            return "\n".join(page.extract_text() or "" for page in doc.pages)

    texts = {"pdf": {k: from_pdf(v) for k, v in papers.items()},
             "scan": {k: scan_text(v, seed, case["id"], k, case["language"]) for k, v in papers.items()}}
    row = {"seed": seed, "id": case["id"], "language": case["language"], "level": render.scan_level(seed, case["id"]), **case["answer"]}
    for kind, text in texts.items():
        seen = read.read_invoice(text["invoice"])
        found = rules.check(seen, read.read_delivery_note(text["delivery_note"]), order, data["vendors"], data["paid_invoices"], rules.limits())
        row[kind] = (bool(found), found[0]["reason"] if found else None)
        if kind == "pdf":
            own = pipeline_checks_only_fields(seen, erp_order(case["purchase_order"]), data["vendors"])
            row["own"] = (own.wrong, own.reason)
    row["nothing"] = (False, None)
    return row


def run_all(seeds=SEEDS) -> list[dict]:
    jobs = [(seed, i) for seed in seeds for i in range(300)]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(run_case, jobs, chunksize=25))


# ------------------------------------------------------------- adding it up
class Tally:
    """Shares per seed, for any part of the cases."""

    def __init__(self, rows: list[dict]):
        self.rows, self.seeds = rows, sorted({r["seed"] for r in rows})

    def share(self, system: str, what: str, keep=lambda r: True) -> dict:
        """``what``: caught, false_alarms or right_reason (as a share of what was caught)."""
        values, top, bottom = [], 0, 0
        for seed in self.seeds:
            part = [r for r in self.rows if r["seed"] == seed and keep(r)]
            s = score(part, {r["id"]: Answer(*r[system]) for r in part})
            hits, n = {"caught": (s["caught"], s["wrong_invoices"]), "false_alarms": (s["false_alarms"], s["correct_invoices"]),
                       "right_reason": (s["right_reason"], s["caught"])}[what]
            top, bottom = top + hits, bottom + n
            if n:
                values.append(hits / n)
        return {**spread(values), "hits": top, "n": bottom}


def pct(share: float) -> str:
    return f"{100 * share:.0f}%"


def cell(s: dict) -> str:
    """Mean over seeds, then the lowest and highest seed."""
    if pct(s["low"]) == pct(s["high"]):
        return f"{pct(s['mean'])} (every seed)"
    return f"{pct(s['mean'])} ({pct(s['low'])} to {pct(s['high'])})"


NAMES = {
    "price_above_tolerance": "Price above tolerance", "quantity": "Quantity", "wrong_total": "Wrong total", "wrong_tax": "Wrong tax",
    "currency": "Swapped currency", "duplicate": "Duplicate invoice", "unknown_vendor": "Unknown vendor", "bank_details": "Changed bank details",
    "not_ordered": "Item never ordered", "not_delivered": "Item not delivered", "unit_confusion": "Box price charged per piece",
    "different_item": "Different item under the same code",
}


# ------------------------------------------------------------- README blocks
def recorded_run(name: str, kind: str) -> dict | None:
    path = RESULTS / f"{name}-seed-1-{kind}.json"
    if not path.exists():
        return None
    run = json.loads(path.read_text(encoding="utf-8"))
    return run if run["complete"] else None


def results_block(rows: list[dict]) -> str:
    out = ["| System | Input | Caught, of 200 | False alarms, of 100 | Missed | Right reason, of those caught | Cost | Time per invoice |",
           "|---|---|---|---|---|---|---|---|"]
    first = [r for r in rows if r["seed"] == 1]
    for label, name, kind, key in (("Approve everything", "approve-everything", "pdf", "nothing"),
                                   ("Rules only", "rules-only", "pdf", "pdf"), ("Rules only", "rules-only", "scans", "scan")):
        s = score(first, {r["id"]: Answer(*r[key]) for r in first})
        run = recorded_run(name, kind)
        same = all(s[k] == run["score"][k] for k in ("caught", "false_alarms", "missed", "right_reason"))
        if not same:
            raise SystemExit(f"{name} on {kind}: the recorded run differs from a fresh one. Record it again with benchmark.run")
        out.append(line(label, kind, run["score"]))
    for label, name in (("This repo's pipeline", "pipeline"), ("One hosted model (Gemini)", "gemini")):
        shown = False
        for kind in ("pdf", "scans"):
            if run := recorded_run(name, kind):
                out.append(line(f"{label}, {run['model']}", kind, run["score"]))
                shown = True
        if not shown:
            out.append(f"| {label} | | pending | pending | pending | pending | pending | pending |")
    return "\n".join(out)


def line(label: str, kind: str, s: dict) -> str:
    speed = s["seconds_per_invoice"]
    return (f"| {label} | {'clean PDF' if kind == 'pdf' else 'scan'} | {s['caught']} | {s['false_alarms']} | {s['missed']} | "
            f"{s['right_reason']} of {s['caught']} | ${s['cost_usd']:.2f} | {'under 0.01 s' if speed < 0.01 else f'{speed:.2f} s'} |")


def kinds_block(rows: list[dict]) -> str:
    """Which planted errors get past which checks."""
    t = Tally(rows)
    out = ["| Planted error | Cases | Rules, clean PDF | Rules, scan | This repo's own checks |", "|---|---|---|---|---|"]
    for reason in REASONS:
        def keep(r, reason=reason):
            return r["reason"] == reason
        out.append(f"| {NAMES[reason]} | {t.share('pdf', 'caught', keep)['n']} | " +
                   " | ".join(cell(t.share(s, "caught", keep)) for s in ("pdf", "scan", "own")) + " |")
    return "\n".join(out)


def blind_block(rows: list[dict]) -> str:
    t = Tally(rows)
    other = t.share("pdf", "caught", lambda r: r["reason"] == "different_item")
    box = t.share("pdf", "caught", lambda r: r["variant"] == "box_count")
    piece = t.share("pdf", "caught", lambda r: r["variant"] == "piece_count")
    named = sum(r["pdf"] == (True, "unit_confusion") for r in rows if r["variant"] == "piece_count")
    return (f"- **A different item under the same code:** {other['hits']} of {other['n']} caught, {cell(other)}. "
            "The rules compare codes and never read the description.\n"
            f"- **A price per box, billed as a price per piece, with the box count left alone:** {box['hits']} of {box['n']} caught, {cell(box)}. "
            "Every number matches the order, and only the word for the unit is different.\n"
            f"- **The same mix-up, but with pieces in the quantity column:** {piece['hits']} of {piece['n']} caught, {cell(piece)}, "
            f"and the right reason was given {named} times. The rule sees a wrong quantity, so it asks the wrong question of the supplier.")


def scans_block(rows: list[dict]) -> str:
    t = Tally(rows)
    out = ["| Input | Invoices | Caught | False alarms | Right reason, of those caught |", "|---|---|---|---|---|"]
    for label, system, level in (("Clean PDF", "pdf", None), ("All scans", "scan", None), ("Light scan", "scan", "light"),
                                 ("Medium scan", "scan", "medium"), ("Heavy scan", "scan", "heavy")):
        def keep(r, level=level):
            return level in (None, r["level"])
        out.append(f"| {label} | {sum(map(keep, rows))} | " +
                   " | ".join(cell(t.share(system, w, keep)) for w in ("caught", "false_alarms", "right_reason")) + " |")
    alarms = [r["scan"][1] for r in rows if not r["wrong"] and r["scan"][0]]
    out += ["", f"Of the {len(alarms)} false alarms on scans, {alarms.count('unreadable')} say that a field could not be read. "
            f"The other {len(alarms) - alarms.count('unreadable')} accuse the supplier of something, because one misread character looks like a planted error."]
    tuned = t.share("scan", "false_alarms", lambda r: r["seed"] == 1)
    fresh = t.share("scan", "false_alarms", lambda r: r["seed"] != 1)
    out += ["", f"The reader was adjusted while looking at the scans of seed 1. There it raises {pct(tuned['mean'])} false alarms. "
            f"On the four seeds it had not seen, it raises {cell(fresh)}. Trust the second number."]
    return "\n".join(out)


def surprise_block(rows: list[dict]) -> str:
    """The case that was not expected."""
    t = Tally(rows)
    pdf, scan = t.share("pdf", "caught"), t.share("scan", "caught")
    if scan["mean"] <= pdf["mean"]:
        raise SystemExit("scans no longer catch more than clean PDFs: rewrite the text about the surprise")
    wrong = [r for r in rows if r["wrong"]]

    def both(system):
        """Caught, and for the right reason, as a share of all wrong invoices."""
        by_seed = [[r for r in wrong if r["seed"] == s] for s in t.seeds]
        return cell(spread([sum(r[system] == (True, r["reason"]) for r in part) / len(part) for part in by_seed]))

    item = [r for r in wrong if r["reason"] == "different_item"]
    lucky = [r for r in item if r["scan"][0]]
    return (f"Worse input catches **more**: {cell(scan)} on scans against {cell(pdf)} on clean PDFs. "
            f"On scans the rules even stop {len(lucky)} of {len(item)} invoices with a different item under the same code, which they cannot see at all. "
            f"None of those {len(lucky)} was stopped for the right reason: a misread character set off some other rule. "
            f"Count only catches with the right reason, and scans fall to {both('scan')} against {both('pdf')}. "
            "A catch rate on its own would have called the scanner an improvement.")


def language_block(rows: list[dict]) -> str:
    t = Tally(rows)
    out = ["| Language | Caught, clean PDF | False alarms, clean PDF | Caught, scan | False alarms, scan |", "|---|---|---|---|---|"]
    for code, name in LANGUAGE.items():
        def keep(r, code=code):
            return r["language"] == code
        out.append(f"| {name} | " + " | ".join(cell(t.share(s, w, keep)) for s in ("pdf", "scan") for w in ("caught", "false_alarms")) + " |")
    n = t.share("pdf", "false_alarms", lambda r: r["language"] == "en")
    out += ["", f"Each seed has only {n['n'] // len(t.seeds)} correct invoices per language, so one invoice moves a false-alarm rate by "
            f"{100 * len(t.seeds) / n['n']:.0f} points. The ranges overlap: this does not show that one language is harder than another."]
    return "\n".join(out)


TRICKS = {
    "price_inside": "A price just inside the 5%", "tax_inside": "Tax just inside the 2%", "other_unit": "Billed in pieces, ordered in boxes, same money",
    "vendor_style": "Company name written another way", "date_style": "Date written another way", "number_style": "Numbers written another way",
    "iban_spacing": "Bank account spaced another way", "po_style": "Order number written another way", "line_order": "Lines in another order",
    "similar_earlier_invoice": "Looks like an earlier paid invoice", "wording": "Item described in other words", "plain": "Nothing special",
}


def alarms_block(rows: list[dict]) -> str:
    t = Tally(rows)
    right = [r for r in rows if not r["wrong"]]
    missing = {r["tricky"] or "plain" for r in right} - set(TRICKS)
    if missing:
        raise SystemExit(f"no name for {missing}")
    out = [f"On the 100 correct invoices of a set, the rules raise {cell(t.share('pdf', 'false_alarms'))} false alarms on clean PDFs "
           f"and {cell(t.share('scan', 'false_alarms'))} on scans.", "",
           "| Correct invoice with | Cases | False alarms, clean PDF | False alarms, scan |", "|---|---|---|---|"]
    for trick, label in TRICKS.items():
        part = [r for r in right if (r["tricky"] or "plain") == trick]
        out.append(f"| {label} | {len(part)} | {sum(r['pdf'][0] for r in part)} | {sum(r['scan'][0] for r in part)} |")
    return "\n".join(out)


def own_block(rows: list[dict]) -> str:
    t = Tally(rows)
    return (f"With every field read perfectly, the checks that the pipeline in this repo runs itself catch {cell(t.share('own', 'caught'))} "
            f"of the wrong invoices, with {cell(t.share('own', 'false_alarms'))} false alarms. They compare price, quantity and vendor name. "
            "They do not look at the bank account, the currency, the sums, earlier payments or the delivery note. "
            "A model in front of them can add to this, and that has not been measured yet.")


def runs_block(rows: list[dict]) -> str:
    seeds = sorted({r["seed"] for r in rows})
    return (f"Every number here comes from {len(seeds)} runs of {len(rows) // len(seeds)} invoices, seeds {seeds[0]} to {seeds[-1]}. "
            "`4% (3% to 6%)` means: the average over the seeds is 4%, the lowest seed gave 3% and the highest 6%.")


BLOCKS = {"results": results_block, "runs": runs_block, "surprise": surprise_block, "blind": blind_block, "kinds": kinds_block,
          "scans": scans_block, "language": language_block, "alarms": alarms_block, "own": own_block}


def readme_with(rows: list[dict], text: str) -> str:
    for name, make in BLOCKS.items():
        pattern = re.compile(rf"(<!-- limits:{name} -->\n).*?(\n<!-- /limits:{name} -->)", re.DOTALL)
        if not pattern.search(text):
            raise SystemExit(f"README.md has no place for '{name}'")
        text = pattern.sub(lambda m: m[1] + make(rows) + m[2], text)
    return text

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="put the numbers into README.md")
    ap.add_argument("--check", action="store_true", help="fail if README.md has other numbers")
    args = ap.parse_args()
    rows = run_all()
    readme = ROOT / "README.md"
    if not (args.write or args.check):
        for name, make in BLOCKS.items():
            print(f"## {name}\n\n{make(rows)}\n")
        return 0
    old = readme.read_text(encoding="utf-8")
    new = readme_with(rows, old)
    if args.write:
        readme.write_text(new, encoding="utf-8")
        print("README.md is up to date" if new == old else "README.md rewritten")
        return 0
    if new != old:
        print("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "README.md", "examples/limits.py")))
        print("README.md and this script disagree. Run: python examples/limits.py --write")
        return 1
    print("README.md and this script agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
