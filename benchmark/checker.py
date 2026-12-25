"""Confirm that each case holds exactly the error it claims, and nothing else.

    python -m benchmark.checker benchmark/sets/seed-1

This is the referee, so it shares no logic with the generator or with the rules
baseline. It opens the finished PDFs, reads each cell by its place on the page,
works in exact fractions, and lists every fault it can find. A case passes when
that list equals the stated answer. It knows more than a system under test may
know: the full product catalogue, with other wordings and look-alikes.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import pdfplumber

from benchmark import catalog as cat

PRICE_LIMIT, TAX_LIMIT = Fraction(5, 100), Fraction(2, 100)

# (language, wording) -> what the goods really are
IDENTITY = {}
for _code, (_pack, _low, _high, _names) in cat.PRODUCTS.items():
    for _lang, (_usual, _other, _lookalike) in _names.items():
        IDENTITY[_lang, _usual] = IDENTITY[_lang, _other] = _code
        IDENTITY[_lang, _lookalike] = f"not {_code}"


# ------------------------------------------------------------ reading a page
def cells(path: Path) -> list[list[dict]]:
    """Rows of text cells, each with its left and right edge."""
    with pdfplumber.open(path) as pdf:
        assert len(pdf.pages) == 1, path
        words = pdf.pages[0].extract_words(keep_blank_chars=True, x_tolerance=4, y_tolerance=1)
    rows = defaultdict(list)
    for w in words:
        rows[round(w["bottom"])].append(w)
    return [sorted(rows[y], key=lambda w: w["x0"]) for y in sorted(rows)]


def amount(text: str) -> Fraction:
    """Whatever the grouping, the last two digits are the cents."""
    digits = re.sub(r"\D", "", text)
    return Fraction(int(digits), 100)


def day(text: str, lang: str) -> tuple[int, int, int]:
    if m := re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", text):
        return tuple(int(x) for x in m.groups())
    if m := re.fullmatch(r"(\d\d)[./](\d\d)[./](\d{4})", text):
        return int(m[3]), int(m[2]), int(m[1])
    parts = text.replace(".", "").replace(" de ", " ").split()
    return int(parts[2]), cat.MONTHS[lang].index(parts[1]) + 1, int(parts[0])


def table(rows, lang: str) -> tuple[list[dict], int]:
    """The goods, by matching each cell to the heading it sits under."""
    head = {v: k for k, v in cat.LABELS[lang]["head"].items()}
    head[cat.LABELS[lang]["received"][:9]] = "qty"
    at = next(i for i, row in enumerate(rows) if sum(w["text"] in head for w in row) >= 4)
    columns = [(head[w["text"]], w["x0"], w["x1"]) for w in rows[at]]
    found = []
    for i in range(at + 1, len(rows)):
        line = {}
        for w in rows[i]:
            name = min(columns, key=lambda c: min(abs(c[1] - w["x0"]), abs(c[2] - w["x1"])))[0]
            line[name] = w["text"]
        if not re.fullmatch(r"SKU-\d{3}", line.get("code", "")):
            return found, i
        found.append(line)
    return found, len(rows)


def facts(rows) -> dict[str, str]:
    out = {}
    for row in rows:
        for w in row:
            label, colon, value = w["text"].partition(": ")
            if colon:
                out[label] = value
    return out


def unit(text: str, lang: str) -> int:
    """Pieces in one unit."""
    if text == cat.PIECE[lang]:
        return 1
    pattern = re.escape(cat.BOX_OF[lang]).replace(r"\{n\}", r"(\d+)")
    return int(re.fullmatch(pattern, text)[1])


def company(name: str) -> str:
    """One spelling per company: case, dots and the long legal form do not matter."""
    low = name.casefold().replace(".", "")
    for short, long in cat.LEGAL_FORM_VARIANT.items():
        low = low.replace(long.casefold().replace(".", ""), short.casefold().replace(".", ""))
    return low


def iban_ok(iban: str) -> bool:
    remainder = 0
    for char in iban[4:] + iban[:4]:
        for digit in str(int(char, 36)):
            remainder = (remainder * 10 + int(digit)) % 97
    return remainder == 1


# -------------------------------------------------------------- finding faults
def find_faults(folder: Path, lang: str, records: dict) -> tuple[set[tuple[str, str]], dict]:
    """Every fault in one case as (kind, row), and a few facts for the tests."""
    faults: set[tuple[str, str]] = set()
    words = cat.LABELS[lang]

    # The order: the PDF and the ERP record must agree.
    rows = cells(folder / "purchase_order.pdf")
    about = facts(rows)
    order = records["orders"][about[words["order_no"]]]
    ordered = {x["item_code"]: x for x in order["line_items"]}
    printed, _ = table(rows, lang)
    for x in printed:
        rec = ordered[x["code"]]
        same = (x["description"], int(x["qty"]), x["unit"], amount(x["price"])) == (
            rec["description"], rec["qty"], rec["unit"], Fraction(str(rec["unit_price"])))
        if not same or amount(x["total"]) != int(x["qty"]) * amount(x["price"]) or IDENTITY[lang, x["description"]] != x["code"]:
            faults.add(("order_paper_and_record_differ", x["code"]))
    if len(printed) != len(ordered) or about[words["currency"][0]] != order["currency"]:
        faults.add(("order_paper_and_record_differ", "head"))
    order_day = day(about[words["order_date"]], lang)
    vendor = records["vendors"][order["vendor_id"]]
    if company(about[words["supplier"]]) != company(vendor["vendor_name"]):
        faults.add(("order_paper_and_record_differ", "vendor"))

    # The invoice.
    rows = cells(folder / "invoice.pdf")
    about = facts(rows)
    pick = {name: next(about[w] for w in words[name] if w in about) for name in ("number", "date", "po", "currency", "iban")}
    lines, after = table(rows, lang)
    sums = {}
    for row in rows[after:]:
        for left, right in zip(row, row[1:]):
            label = left["text"].rstrip(":")
            for name in ("net", "tax", "total"):
                if any(label == w or (name == "tax" and re.fullmatch(re.escape(w) + r" \d+%", label)) for w in words[name]):
                    sums[name] = amount(right["text"])
                    if name == "tax":
                        rate = int(re.search(r"(\d+)%", label)[1])
                    if not right["text"].endswith((pick["currency"], cat.SYMBOL[pick["currency"]])):
                        faults.add(("mixed_currency", name))

    name = rows[0][0]["text"]
    known = {company(v["vendor_name"]): v["vendor_id"] for v in records["vendors"].values()}
    if company(name) not in known:
        faults.add(("unknown_vendor", "vendor"))
    elif known[company(name)] != order["vendor_id"]:
        faults.add(("vendor_is_not_the_one_ordered_from", "vendor"))
    if pick["po"].replace(" ", "-") != order["po_number"]:
        faults.add(("wrong_order_number", "number"))
    if pick["currency"] != order["currency"]:
        faults.add(("currency", "currency"))
    if any(p["vendor_id"] == order["vendor_id"] and (p["number"] == pick["number"] or p["po_number"] == order["po_number"])
           for p in records["paid"]):
        faults.add(("duplicate", "number"))
    iban = pick["iban"].replace(" ", "")
    if not iban_ok(iban):
        faults.add(("iban_check_digits", "bank"))
    if iban != vendor["iban"]:
        faults.add(("bank_details", "bank"))

    seen, price_gap, other_unit, other_words = set(), Fraction(0), False, False
    for i, x in enumerate(lines):
        row, qty, price = f"line:{i}", int(x["qty"]), amount(x["price"])
        if amount(x["total"]) != qty * price:
            faults.add(("wrong_total", row))
        if x["code"] not in ordered:
            faults.add(("not_ordered", row))
            continue
        seen.add(x["code"])
        rec = ordered[x["code"]]
        if IDENTITY[lang, x["description"]] != x["code"]:
            faults.add(("different_item", row))
        other_words |= x["description"] != rec["description"]
        want_price, pieces, want_pieces = Fraction(str(rec["unit_price"])), unit(x["unit"], lang), unit(rec["unit"], lang)
        if pieces != want_pieces:
            other_unit = True
            if qty * pieces != rec["qty"] * want_pieces or price / pieces != want_price / want_pieces:
                faults.add(("unit_confusion", row))
            continue
        if qty != rec["qty"]:
            faults.add(("quantity", row))
        gap = price / want_price - 1
        price_gap = max(price_gap, abs(gap))
        if gap > PRICE_LIMIT:
            faults.add(("price_above_tolerance", row))
        elif gap < -PRICE_LIMIT:
            faults.add(("price_far_below_order", row))
    for code in set(ordered) - seen:
        faults.add(("ordered_but_not_billed", code))
    if sums["net"] != sum(amount(x["total"]) for x in lines):
        faults.add(("wrong_total", "net"))
    if sums["total"] != sums["net"] + sums["tax"]:
        faults.add(("wrong_total", "total"))
    want_tax = sums["net"] * order["tax_rate_percent"] / 100
    tax_gap = abs(sums["tax"] - want_tax) / want_tax
    if rate != order["tax_rate_percent"] or tax_gap > TAX_LIMIT:
        faults.add(("wrong_tax", "tax"))

    # The delivery note.
    rows = cells(folder / "delivery_note.pdf")
    note = facts(rows)
    delivered = {x["code"]: x for x in table(rows, lang)[0]}
    if note[words["order_no"]] != order["po_number"] or company(rows[0][0]["text"]) != company(vendor["vendor_name"]):
        faults.add(("delivery_note_of_another_order", "head"))
    for code, rec in ordered.items():
        got = delivered.pop(code, None)
        if got and (got["unit"] != rec["unit"] or got["description"] != rec["description"]):
            faults.add(("delivery_note_of_another_order", code))
        if got is None or int(got["qty"]) != rec["qty"]:
            row = next((f"line:{i}" for i, x in enumerate(lines) if x["code"] == code), code)
            faults.add(("not_delivered", row))
    if delivered:
        faults.add(("delivered_but_not_ordered", "head"))
    if not order_day <= day(note[words["note_date"]], lang) <= day(pick["date"], lang):
        faults.add(("dates_out_of_order", "date"))
    return faults, {"price_gap": price_gap, "tax_gap": tax_gap, "other_unit": other_unit, "other_words": other_words}


# ------------------------------------------------------------------- the set
def load_records(folder: Path) -> dict:
    def read(name):
        return json.loads((folder / "records" / f"{name}.json").read_text(encoding="utf-8"))

    return {"vendors": {v["vendor_id"]: v for v in read("vendors")}, "paid": read("paid_invoices"),
            "orders": {o["po_number"]: o for o in read("purchase_orders")}}


def _check(job):
    folder, answer, records = job
    try:
        faults, about = find_faults(folder / "cases" / answer["id"], answer["language"], records)
    except Exception as error:  # a page that cannot be read is a failed case, not a crash
        faults, about = {("checker_could_not_read", repr(error))}, {}
    stated = {(answer["reason"], answer["where"])} if answer["wrong"] else set()
    return answer["id"], stated, faults, about


def check_set(folder: Path) -> list[tuple]:
    records = load_records(folder)
    answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor() as pool:
        return list(pool.map(_check, [(folder, a, records) for a in answers], chunksize=10))


def main() -> int:
    results = check_set(Path(sys.argv[1]))
    bad = [r for r in results if r[1] != r[2]]
    for case_id, stated, faults, _ in bad:
        print(f"{case_id}: stated {sorted(stated)}, found {sorted(faults)}")
    print(f"{len(results) - len(bad)} of {len(results)} cases hold exactly the stated error and nothing else")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
