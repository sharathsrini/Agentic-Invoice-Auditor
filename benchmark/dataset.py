"""What a system under test is given, and what it must answer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

#: The reasons an answer may give. One planted error always has one of these.
REASONS = (
    "price_above_tolerance", "quantity", "wrong_total", "wrong_tax", "currency", "duplicate",
    "unknown_vendor", "bank_details", "not_ordered", "not_delivered", "unit_confusion", "different_item",
)


@dataclass(frozen=True)
class Case:
    """One invoice with everything a clerk would have on the desk. No answer in here."""

    id: str
    language: str
    invoice: Path          # PDF, or JPEG when the run uses scans
    delivery_note: Path    # PDF, or JPEG when the run uses scans
    purchase_order_pdf: Path
    purchase_order: dict   # the buyer's own record of the order
    vendors: list[dict]    # everyone the buyer deals with, with the bank account on file
    paid_invoices: list[dict]


@dataclass(frozen=True)
class Answer:
    wrong: bool
    reason: str | None = None   # one of REASONS: the main thing that is wrong
    note: str = ""
    cost_usd: float = 0.0
    extra: dict = field(default_factory=dict)


def load_cases(folder: Path, scans: bool = False) -> list[Case]:
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    vendors, paid = read("records/vendors.json"), read("records/paid_invoices.json")
    orders = {o["po_number"]: o for o in read("records/purchase_orders.json")}
    end = "_scan.jpg" if scans else ".pdf"
    cases = []
    for a in read("answers.json"):
        at = folder / "cases" / a["id"]
        cases.append(Case(a["id"], a["language"], at / f"invoice{end}", at / f"delivery_note{end}",
                          at / "purchase_order.pdf", orders[a["po_number"]], vendors, paid))
    return cases


def load_answers(folder: Path) -> list[dict]:
    return json.loads((folder / "answers.json").read_text(encoding="utf-8"))
