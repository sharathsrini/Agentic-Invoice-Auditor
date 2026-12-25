"""Make 300 invoice cases from one seed: 100 correct, 200 with one planted error.

    python -m benchmark.generate --seed 1

The same seed gives the same files, byte for byte, with the library versions in
``uv.lock``. Money is held as whole cents, so nothing here depends on floats.

How an error is planted: the three papers and the records are made correct
first. Then exactly one thing is changed in one place, and any sum that follows
from it is worked out again. ``benchmark/checker.py`` confirms the result
without using any code from this file.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import random
import unicodedata
from pathlib import Path

from benchmark import catalog as cat

ERRORS = {
    "price_above_tolerance": ("near", "far"),
    "quantity": ("few_more", "many_more"),
    "wrong_total": ("sum", "line"),
    "wrong_tax": ("amount", "rate"),
    "currency": ("swapped",),
    "duplicate": ("same_number", "new_number"),
    "unknown_vendor": ("stranger", "lookalike"),
    "bank_details": ("new_account", "few_digits"),
    "not_ordered": ("extra_line",),
    "not_delivered": ("missing_line", "short"),
    "unit_confusion": ("box_count", "piece_count"),
    "different_item": ("same_code",),
}
TRICKY = (
    "price_inside", "tax_inside", "date_style", "number_style", "vendor_style", "other_unit",
    "line_order", "iban_spacing", "wording", "similar_earlier_invoice", "po_style",
)
N_CORRECT, N_TRICKY, N_WRONG = 100, 33, 200


# ------------------------------------------------------------------ helpers
def div_round(a: int, b: int) -> int:
    """a / b rounded half up, for whole numbers that are not negative."""
    return (2 * a + b) // (2 * b)


def tax_on(net: int, rate: int) -> int:
    return div_round(net * rate, 100)


def iban_check_digits(country: str, account: str) -> str:
    """The two check digits of an IBAN (ISO 13616, remainder 97)."""
    digits = "".join(str(int(c, 36)) for c in account + country + "00")
    return f"{98 - int(digits) % 97:02d}"


def make_iban(rng: random.Random, country: str) -> str:
    zeros, free = {"GB": ("DEMO000000", 8), "DE": ("0" * 8, 10), "ES": ("0" * 10, 10), "FR": ("0" * 10, 13)}[country]
    account = zeros + "".join(rng.choice("0123456789") for _ in range(free))
    return country + iban_check_digits(country, account) + account


def group4(iban: str) -> str:
    return " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))


def plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def unit_text(lang: str, unit: str, pack: int) -> str:
    return cat.BOX_OF[lang].format(n=pack) if unit == "box" else cat.PIECE[lang]


def add_up(doc: dict) -> None:
    """Work out net, tax and total again from the lines."""
    doc["net"] = sum(line["total"] for line in doc["lines"])
    doc["tax"] = tax_on(doc["net"], doc["tax_rate"])
    doc["total"] = doc["net"] + doc["tax"]


# ------------------------------------------------------------------ records
def make_vendors(seed: int) -> list[dict]:
    rng = random.Random(f"{seed}/vendors")
    vendors = []
    for lang in cat.LANGUAGES:
        for stem, form, street, town in cat.VENDORS[lang]:
            vendors.append({
                "vendor_id": f"VEND-{len(vendors) + 1:03d}",
                "vendor_name": f"{stem} {form}",
                "country": cat.COUNTRY[lang],
                "currency": rng.choice(("GBP", "USD")) if lang == "en" else "EUR",
                "iban": make_iban(rng, cat.COUNTRY[lang]),
                "address": f"{street}, {town}",
            })
    return vendors


def invoice_number(rng: random.Random, vendor: dict, year: int) -> str:
    return f"{plain(vendor['vendor_name'])[:2].upper()}-{year % 100}-{rng.randrange(1000, 9900)}"


def plan(seed: int) -> list[dict]:
    """Which case gets which error, trick and language."""
    rng = random.Random(f"{seed}/plan")
    todo = [{"error": None, "variant": None, "tricky": None} for _ in range(N_CORRECT - N_TRICKY)]
    todo += [{"error": None, "variant": None, "tricky": TRICKY[i % len(TRICKY)]} for i in range(N_TRICKY)]
    kinds = list(ERRORS)
    counts = [N_WRONG // len(kinds) + (i < N_WRONG % len(kinds)) for i in range(len(kinds))]
    for kind, count in zip(kinds, counts):
        for i in range(count):
            todo.append({"error": kind, "variant": ERRORS[kind][i % len(ERRORS[kind])], "tricky": None})
    # Each run of four gets each language once, in a random order.
    for start in range(0, len(todo), 4):
        langs = list(cat.LANGUAGES)
        rng.shuffle(langs)
        for item, lang in zip(todo[start:start + 4], langs):
            item["language"] = lang
    rng.shuffle(todo)
    return todo


# ------------------------------------------------------------------ one case
def make_correct(rng: random.Random, lang: str, vendor: dict, po_number: str, boxed_first: bool) -> dict:
    rate = cat.TAX_RATE[lang]
    n_lines = rng.choice((2, 2, 3, 3, 3, 4, 5))
    codes = rng.sample(sorted(cat.PRODUCTS), n_lines)
    if boxed_first and all(cat.PRODUCTS[c][0] == 1 for c in codes):
        codes[0] = rng.choice([c for c in sorted(cat.PRODUCTS) if cat.PRODUCTS[c][0] > 1])
    lines = []
    for code in codes:
        pack, low, high, names = cat.PRODUCTS[code]
        qty = rng.randrange(4, 41)
        # Box prices divide evenly by the pack size, so a price per piece exists.
        price = pack * div_round(rng.randrange(low, high), pack)
        unit = "box" if pack > 1 else "piece"
        lines.append({"code": code, "description": names[lang][0], "qty": qty, "unit": unit, "pack": pack,
                      "unit_text": unit_text(lang, unit, pack), "unit_price": price, "total": qty * price})
    ordered = dt.date(2025, 1, 6) + dt.timedelta(days=rng.randrange(300))
    delivered = ordered + dt.timedelta(days=rng.randrange(3, 21))
    issued = delivered + dt.timedelta(days=rng.randrange(1, 11))
    order = {"number": po_number, "date": ordered.isoformat(), "vendor_id": vendor["vendor_id"],
             "vendor_name": vendor["vendor_name"], "currency": vendor["currency"], "tax_rate": rate, "lines": lines}
    add_up(order)
    note = {"number": f"LN-{rng.randrange(10000, 99999)}", "date": delivered.isoformat(), "po_number": po_number,
            "vendor_name": vendor["vendor_name"], "lines": copy.deepcopy(lines)}
    invoice = {"number": invoice_number(rng, vendor, issued.year), "date": issued.isoformat(), "date_style": "usual",
               "number_style": "usual", "po_number": po_number, "vendor_name": vendor["vendor_name"],
               "vendor_address": vendor["address"], "currency": vendor["currency"], "iban": vendor["iban"],
               "iban_text": group4(vendor["iban"]), "tax_rate": rate, "lines": copy.deepcopy(lines),
               "layout": rng.randrange(3)}
    add_up(invoice)
    return {"language": lang, "vendor_id": vendor["vendor_id"], "invoice": invoice, "purchase_order": order, "delivery_note": note}


def make_tricky(rng: random.Random, case: dict, vendor: dict, paid: list[dict], trick: str) -> None:
    """Change how a correct invoice looks. It stays correct."""
    inv, lang = case["invoice"], case["language"]
    if trick == "price_inside":
        # The dearest line, so that rounding to a cent cannot push it over 5%.
        line = max(inv["lines"], key=lambda x: x["unit_price"])
        line["unit_price"] = div_round(line["unit_price"] * rng.randrange(1035, 1048), 1000)
        line["total"] = line["qty"] * line["unit_price"]
        add_up(inv)
    elif trick == "tax_inside":
        inv["tax"] = div_round(inv["tax"] * rng.randrange(1008, 1017), 1000)
        inv["total"] = inv["net"] + inv["tax"]
    elif trick == "date_style":
        inv["date_style"] = rng.choice(("iso", "other"))
    elif trick == "number_style":
        inv["number_style"] = "other"
    elif trick == "vendor_style":
        stem, _, form = inv["vendor_name"].rpartition(" ")
        inv["vendor_name"] = rng.choice((inv["vendor_name"].upper(), f"{stem} {cat.LEGAL_FORM_VARIANT[form]}"))
    elif trick == "other_unit":
        line = next(x for x in inv["lines"] if x["unit"] == "box")
        line.update(qty=line["qty"] * line["pack"], unit_price=line["unit_price"] // line["pack"],
                    unit="piece", unit_text=cat.PIECE[lang])
    elif trick == "line_order":
        inv["lines"].reverse()
    elif trick == "iban_spacing":
        inv["iban_text"] = inv["iban"]
    elif trick == "wording":
        for line in inv["lines"]:
            line["description"] = cat.PRODUCTS[line["code"]][3][lang][1]
    elif trick == "similar_earlier_invoice":
        head, _, last = inv["number"].rpartition("-")
        paid.append({"number": f"{head}-{int(last) - 1}", "vendor_id": vendor["vendor_id"],
                     "po_number": f"PO-{rng.randrange(100, 999)}", "date": shift(inv["date"], -rng.randrange(20, 40)),
                     "currency": inv["currency"], "total": inv["total"]})
    elif trick == "po_style":
        inv["po_number"] = inv["po_number"].replace("-", " ")
    else:
        raise ValueError(trick)


def shift(iso: str, days: int) -> str:
    return (dt.date.fromisoformat(iso) + dt.timedelta(days=days)).isoformat()


def plant(rng: random.Random, case: dict, vendor: dict, paid: list[dict], kind: str, variant: str) -> str:
    """Plant one error. Returns the row of the invoice where it can be seen."""
    inv, note, lang = case["invoice"], case["delivery_note"], case["language"]
    i = rng.randrange(len(inv["lines"]))
    line = inv["lines"][i]

    if kind == "price_above_tolerance":
        permille = rng.randrange(1055, 1080) if variant == "near" else rng.randrange(1120, 1400)
        line["unit_price"] = div_round(line["unit_price"] * permille, 1000)
        line["total"] = line["qty"] * line["unit_price"]
        add_up(inv)
        return f"line:{i}"
    if kind == "quantity":
        line["qty"] += rng.randrange(1, 4) if variant == "few_more" else rng.randrange(8, 30)
        line["total"] = line["qty"] * line["unit_price"]
        add_up(inv)
        return f"line:{i}"
    if kind == "wrong_total":
        if variant == "sum":
            inv["total"] += div_round(inv["total"] * rng.randrange(10, 200), 1000)
            return "total"
        line["total"] += div_round(line["total"] * rng.randrange(20, 250), 1000)
        add_up(inv)
        return f"line:{i}"
    if kind == "wrong_tax":
        if variant == "rate":
            inv["tax_rate"] = rng.choice(cat.OTHER_TAX_RATES[lang])
            add_up(inv)
        else:
            inv["tax"] = div_round(inv["tax"] * rng.choice((rng.randrange(600, 950), rng.randrange(1050, 1400))), 1000)
            inv["total"] = inv["net"] + inv["tax"]
        return "tax"
    if kind == "currency":
        inv["currency"] = rng.choice([c for c in ("EUR", "GBP", "USD") if c != inv["currency"]])
        return "currency"
    if kind == "duplicate":
        earlier = {"number": inv["number"], "vendor_id": vendor["vendor_id"], "po_number": inv["po_number"],
                   "date": inv["date"], "currency": inv["currency"], "total": inv["total"]}
        if variant == "new_number":
            head, _, last = inv["number"].rpartition("-")
            inv["number"] = f"{head}-{int(last) + rng.randrange(3, 60)}"
            inv["date"] = shift(inv["date"], rng.randrange(5, 25))
        paid.append(earlier)
        return "number"
    if kind == "unknown_vendor":
        if variant == "stranger":
            inv["vendor_name"] = " ".join(rng.choice(cat.STRANGERS[lang]))
        else:
            inv["vendor_name"] = misspell(rng, inv["vendor_name"])
        return "vendor"
    if kind == "bank_details":
        country = inv["iban"][:2]
        if variant == "new_account":
            new = inv["iban"]
            while new == inv["iban"]:
                new = make_iban(rng, country)
        else:
            digits = list(inv["iban"][4:])
            for at in rng.sample(range(len(digits) - 6, len(digits)), 2):
                digits[at] = str((int(digits[at]) + rng.randrange(1, 10)) % 10)
            new = country + iban_check_digits(country, "".join(digits)) + "".join(digits)
        inv["iban"], inv["iban_text"] = new, group4(new)
        return "bank"
    if kind == "not_ordered":
        used = {x["code"] for x in inv["lines"]}
        code = rng.choice([c for c in sorted(cat.PRODUCTS) if c not in used])
        pack, low, high, names = cat.PRODUCTS[code]
        price, qty, unit = pack * div_round(rng.randrange(low, high), pack), rng.randrange(1, 9), "box" if pack > 1 else "piece"
        inv["lines"].append({"code": code, "description": names[lang][0], "qty": qty, "unit": unit, "pack": pack,
                             "unit_text": unit_text(lang, unit, pack), "unit_price": price, "total": qty * price})
        add_up(inv)
        return f"line:{len(inv['lines']) - 1}"
    if kind == "not_delivered":
        if variant == "missing_line":
            del note["lines"][i]
        else:
            note["lines"][i]["qty"] -= rng.randrange(1, note["lines"][i]["qty"] // 2 + 1)
        return f"line:{i}"
    if kind == "unit_confusion":
        # The unit says "piece" but the price is still the price of a whole box.
        i, line = next((k, x) for k, x in enumerate(inv["lines"]) if x["unit"] == "box")
        line["unit"], line["unit_text"] = "piece", cat.PIECE[lang]
        if variant == "piece_count":
            line["qty"] *= line["pack"]
            line["total"] = line["qty"] * line["unit_price"]
            add_up(inv)
        return f"line:{i}"
    if kind == "different_item":
        line["description"] = cat.PRODUCTS[line["code"]][3][lang][2]
        return f"line:{i}"
    raise ValueError(kind)


def misspell(rng: random.Random, name: str) -> str:
    """Swap one letter inside the first word for one that looks close."""
    close = {"a": "e", "e": "a", "i": "l", "l": "i", "o": "u", "u": "o", "n": "m", "m": "n", "r": "n", "t": "f"}
    first = name.split(" ")[0]
    at = rng.choice([k for k in range(2, len(first)) if first[k] in close])
    return name[:at] + close[first[at]] + name[at + 1:]


# ------------------------------------------------------------------ the set
def make_set(seed: int) -> dict:
    vendors = make_vendors(seed)
    by_lang = {lang: vendors[6 * i:6 * i + 6] for i, lang in enumerate(cat.LANGUAGES)}
    rng = random.Random(f"{seed}/records")
    paid = []
    for vendor in vendors:
        for _ in range(4):
            paid.append({"number": invoice_number(rng, vendor, 2024), "vendor_id": vendor["vendor_id"],
                         "po_number": f"PO-{rng.randrange(100, 999)}",
                         "date": (dt.date(2024, 2, 1) + dt.timedelta(days=rng.randrange(300))).isoformat(),
                         "currency": vendor["currency"], "total": rng.randrange(20000, 900000)})
    po_numbers = rng.sample(range(1001, 9999), N_CORRECT + N_WRONG)
    cases, seen = [], {p["number"] for p in paid}
    for i, todo in enumerate(plan(seed)):
        attempt = 0
        while True:  # a new draw if two invoices would share a number by chance
            case_rng = random.Random(f"{seed}/case/{i}/{attempt}")
            vendor = case_rng.choice(by_lang[todo["language"]])
            boxed = todo["tricky"] == "other_unit" or todo["error"] == "unit_confusion"
            case = make_correct(case_rng, todo["language"], vendor, f"PO-{po_numbers[i]}", boxed)
            extra, where = [], None
            if todo["tricky"]:
                make_tricky(case_rng, case, vendor, extra, todo["tricky"])
            if todo["error"]:
                where = plant(case_rng, case, vendor, extra, todo["error"], todo["variant"])
            numbers = {case["invoice"]["number"]} | {p["number"] for p in extra}
            if not numbers & seen:
                break
            attempt += 1
        seen |= numbers
        paid += extra
        cases.append({"id": f"case-{i + 1:03d}", **case,
                      "answer": {"wrong": todo["error"] is not None, "reason": todo["error"], "variant": todo["variant"],
                                 "tricky": todo["tricky"], "where": where}})
    paid.sort(key=lambda p: (p["vendor_id"], p["date"], p["number"]))
    return {"seed": seed, "vendors": vendors, "paid_invoices": paid, "cases": cases}


def erp_order(order: dict) -> dict:
    """The purchase order as the ERP holds it: the same shape as data/ERP_mockdata, prices in money, not cents."""
    return {"po_number": order["number"], "vendor_id": order["vendor_id"], "order_date": order["date"],
            "currency": order["currency"], "tax_rate_percent": order["tax_rate"],
            "line_items": [{"item_code": x["code"], "description": x["description"], "qty": x["qty"], "unit": x["unit_text"],
                            "unit_price": x["unit_price"] / 100, "currency": order["currency"]} for x in order["lines"]]}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def write_records(data: dict, out: Path) -> None:
    records = out / "records"
    records.mkdir(parents=True, exist_ok=True)
    write_json(records / "vendors.json", data["vendors"])
    write_json(records / "paid_invoices.json", [{**p, "total": p["total"] / 100} for p in data["paid_invoices"]])
    write_json(records / "purchase_orders.json", [erp_order(c["purchase_order"]) for c in data["cases"]])
    # The answers sit in their own file. The runner never hands it to a system under test.
    write_json(out / "answers.json", [{"id": c["id"], "language": c["language"], "po_number": c["purchase_order"]["number"],
                                       **c["answer"]} for c in data["cases"]])


def main() -> None:
    from benchmark.render import render_set

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help="default: benchmark/sets/seed-<seed>")
    ap.add_argument("--no-scans", action="store_true", help="PDFs only, which is much quicker")
    args = ap.parse_args()
    out = args.out or Path(__file__).parent / "sets" / f"seed-{args.seed}"
    data = make_set(args.seed)
    write_records(data, out)
    files = render_set(data, out, scans=not args.no_scans)
    print(f"{len(data['cases'])} cases and {files} files in {out}")


if __name__ == "__main__":
    main()
