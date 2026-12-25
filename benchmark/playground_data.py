"""Write playground/data/rounds.json: the invoices the page shows, and what the rules said.

    python -m benchmark.playground_data

Invoices from seed 1 with at most three lines, so that they fit on a phone.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from benchmark import read, render, rules
from benchmark.adapters import apply_rules
from benchmark.dataset import Case
from benchmark.generate import erp_order, make_set
from benchmark.ocr import scan_text

ROOT = Path(__file__).resolve().parent.parent
SEED, N_PLAIN, N_TRICKY, PER_KIND = 1, 3, 4, 1
WORDS = ("number", "date", "po", "currency", "net", "tax", "total", "iban")


def pdf_text(pdf: bytes) -> str:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        return "\n".join(page.extract_text() or "" for page in doc.pages)


def round_of(data: dict, case: dict) -> dict:
    """One case as the page needs it. ``read`` is what the pattern reader made of the clean PDF."""
    inv, note, order = case["invoice"], case["delivery_note"], case["purchase_order"]
    papers = {name: render.DRAW[name](case) for name in ("invoice", "delivery_note")}
    desk = Case(case["id"], case["language"], Path(), Path(), Path(), erp_order(order), data["vendors"],
                [{**p, "total": p["total"] / 100} for p in data["paid_invoices"]])
    clean = {k: pdf_text(v) for k, v in papers.items()}
    scans = {k: scan_text(v, data["seed"], case["id"], k, case["language"]) for k, v in papers.items()}

    def verdict(texts):
        a = apply_rules(texts["invoice"], texts["delivery_note"], desk)
        return {"wrong": a.wrong, "reason": a.reason, "row": a.extra.get("row")}

    from benchmark.catalog import LABELS

    words = LABELS[case["language"]]
    return {
        "id": case["id"], "language": case["language"], "truth": {k: case["answer"][k] for k in ("wrong", "reason", "variant", "tricky", "where")},
        "labels": {**{w: words[w][inv["layout"]] for w in WORDS}, "invoice": words["invoice"], "order": words["order"], "received": words["received"]},
        "invoice": {**{k: inv[k] for k in ("vendor_name", "number", "po_number", "currency", "iban", "net", "tax_rate", "tax", "total", "number_style")},
                    "iban_text": inv["iban_text"], "date_text": render.date_text(inv["date"], case["language"], inv["date_style"]),
                    "lines": [{k: x[k] for k in ("code", "description", "qty", "unit_text", "unit_price", "total")} for x in inv["lines"]]},
        "read": read.read_invoice(clean["invoice"]),
        "delivered": read.read_delivery_note(clean["delivery_note"]),
        "order": {**rules.order_in_cents(erp_order(order)), "net": order["net"], "tax": order["tax"], "total": order["total"],
                  "lines": [{k: x[k] for k in ("code", "description", "qty", "unit_text", "unit_price", "total")} for x in order["lines"]]},
        "vendor": next({k: v[k] for k in ("vendor_id", "vendor_name", "iban")} for v in data["vendors"] if v["vendor_id"] == case["vendor_id"]),
        "rules": {"pdf": verdict(clean), "scan": verdict(scans)},
    }


def choose(cases: list[dict]) -> list[dict]:
    """For each language: every kind of error once, and some correct invoices, plain and tricky."""
    short = [c for c in cases if len(c["purchase_order"]["lines"]) <= 3 and len(c["invoice"]["lines"]) <= 3]
    # The game opens with a price or quantity that is far off, so take those where there is a choice.
    short.sort(key=lambda c: c["answer"]["variant"] not in ("far", "many_more"))
    room, picked = {}, []
    for c in short:
        a = c["answer"]
        key = (c["language"], a["reason"] or ("tricky" if a["tricky"] else "plain"))
        if room.setdefault(key, {"plain": N_PLAIN, "tricky": N_TRICKY}.get(key[1], PER_KIND)) > 0:
            room[key] -= 1
            picked.append(c)
    return sorted(picked, key=lambda c: c["id"])


def model_runs(ids: set[str]) -> list[dict]:
    """Complete runs of paid models, if any were recorded."""
    runs = []
    for path in sorted((ROOT / "benchmark" / "results").glob("*-seed-1-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["complete"] and run.get("model"):
            runs.append({"name": f"{run['system']} ({run['model']})", "input": run["input"], "score": brief(run["score"]),
                         "answers": {k: {"wrong": v.get("wrong", False), "reason": v.get("reason")} for k, v in run["answers"].items() if k in ids}})
    return runs


def brief(s: dict) -> dict:
    return {k: s[k] for k in ("wrong_invoices", "correct_invoices", "caught", "missed", "false_alarms", "right_reason")}


def make() -> dict:
    logging.disable(logging.WARNING)
    data = make_set(SEED)
    chosen = choose(data["cases"])
    used = {c["vendor_id"] for c in chosen}
    results = ROOT / "benchmark" / "results"
    return {
        "seed": SEED, "limits": rules.limits(),
        "vendors": [{k: v[k] for k in ("vendor_id", "vendor_name", "iban")} for v in data["vendors"]],
        "paid": [p for p in data["paid_invoices"] if p["vendor_id"] in used],
        "rounds": [round_of(data, c) for c in chosen],
        "all300": {kind: brief(json.loads((results / f"rules-only-seed-1-{kind}.json").read_text(encoding="utf-8"))["score"]) for kind in ("pdf", "scans")},
        "models": model_runs({c["id"] for c in chosen}),
    }


if __name__ == "__main__":
    out = ROOT / "playground" / "data" / "rounds.json"
    out.write_text(json.dumps(make(), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(out, out.stat().st_size, "bytes")
