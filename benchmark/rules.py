"""The rules baseline: compare fields with the records. No model, no language.

The limits come from ``config/rules.yaml``. To them this adds plain look-ups in
the vendor list, the paid invoices and the delivery note. A longer rule book
could catch more. ``playground/js/engine.js`` holds the same checks for the
browser, and a test compares the two.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache
def limits() -> dict:
    path = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"
    rules = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {"price": rules["tolerances"]["price_difference_percent"],
            "quantity": rules["tolerances"]["quantity_difference_percent"],
            "tax": rules["tolerances"]["tax_difference_percent"],
            "currencies": rules["accepted_currencies"]}


def same_name(name: str) -> str:
    """Capitals, dots and spaces do not matter. Other spellings do."""
    return re.sub(r"[\W_]", "", name.lower())


def off_by_more(value: int, expected: int, percent: int) -> bool:
    """|value - expected| > percent of expected, in whole numbers."""
    return 100 * abs(value - expected) > percent * expected


def check(invoice: dict, delivered: list[dict], order: dict, vendors: list[dict], paid: list[dict], rules: dict) -> list[dict]:
    """Every rule that fires, most telling first. Money in cents.

    ``order`` has number, vendor_id, currency, tax_rate and lines of code, qty, unit_price.
    """
    found: list[dict] = []

    def add(reason, row, note):
        found.append({"reason": reason, "row": row, "note": note})

    vendor = next((v for v in vendors if v["vendor_id"] == order["vendor_id"]), None)
    names = {same_name(v["vendor_name"]) for v in vendors}
    if invoice["vendor_name"] and same_name(invoice["vendor_name"]) not in names:
        add("unknown_vendor", "vendor", "the name is not on the vendor list")
    if invoice["currency"] and (invoice["currency"] != order["currency"] or invoice["currency"] not in rules["currencies"]):
        add("currency", "currency", f"ordered in {order['currency']}, billed in {invoice['currency']}")
    if any(p["vendor_id"] == order["vendor_id"] and (p["number"] == invoice["number"] or p["po_number"] == order["number"]) for p in paid):
        add("duplicate", "number", "this number or this order was already paid")
    if invoice["iban"] and invoice["iban"] != vendor["iban"]:
        add("bank_details", "bank", "not the account on file")

    ordered = {x["code"]: x for x in order["lines"]}
    arrived = {x["code"]: x["qty"] for x in delivered}
    for i, line in enumerate(invoice["lines"]):
        want = ordered.get(line["code"])
        if want is None:
            add("not_ordered", f"line:{i}", f"{line['code']} is not on the order")
            continue
        if line["unit_price"] is not None and off_by_more(line["unit_price"], want["unit_price"], rules["price"]):
            add("price_above_tolerance", f"line:{i}", f"the price is more than {rules['price']}% off the order")
        if line["qty"] is not None:
            if off_by_more(line["qty"], want["qty"], rules["quantity"]):
                add("quantity", f"line:{i}", f"ordered {want['qty']}, billed {line['qty']}")
            elif arrived.get(line["code"], 0) is not None and arrived.get(line["code"], 0) < line["qty"]:
                add("not_delivered", f"line:{i}", f"delivered {arrived.get(line['code'], 0)}, billed {line['qty']}")

    for i, line in enumerate(invoice["lines"]):
        if None not in (line["qty"], line["unit_price"], line["total"]) and line["qty"] * line["unit_price"] != line["total"]:
            add("wrong_total", f"line:{i}", "quantity times price is not the line amount")
    line_totals = [x["total"] for x in invoice["lines"]]
    if invoice["net"] is not None and line_totals and None not in line_totals and sum(line_totals) != invoice["net"]:
        add("wrong_total", "total", "the lines do not add up to the net amount")
    if None not in (invoice["net"], invoice["tax"], invoice["total"]) and invoice["net"] + invoice["tax"] != invoice["total"]:
        add("wrong_total", "total", "net plus tax is not the total")
    if None not in (invoice["net"], invoice["tax"]) and off_by_more(100 * invoice["tax"], invoice["net"] * order["tax_rate"], rules["tax"]):
        add("wrong_tax", "tax", f"the tax is more than {rules['tax']}% off")

    # rules.yaml: a missing field is flagged. This is what a bad scan runs into.
    missing = [k for k in ("vendor_name", "number", "date", "po_number", "currency", "iban", "net", "tax", "total") if invoice[k] is None]
    missing += [f"{k} of {x['code']}" for x in invoice["lines"] for k in ("qty", "unit_price", "total") if x[k] is None]
    missing += [f"delivered {x['code']}" for x in delivered if x["qty"] is None]
    if not invoice["lines"]:
        missing.append("lines")
    if missing:
        add("unreadable", None, "could not read: " + ", ".join(missing))
    return found


def order_in_cents(order: dict) -> dict:
    """The ERP record with prices in whole cents."""
    return {"number": order["po_number"], "vendor_id": order["vendor_id"], "currency": order["currency"],
            "tax_rate": order["tax_rate_percent"],
            "lines": [{"code": x["item_code"], "qty": x["qty"], "unit_price": round(x["unit_price"] * 100)} for x in order["line_items"]]}
