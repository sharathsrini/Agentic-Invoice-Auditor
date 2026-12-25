"""Make the six sample invoices in data/incoming and the mock ERP records behind them.

    python -m benchmark.samples

These are for trying the pipeline by hand. They are not part of the 300 cases.
"""

from __future__ import annotations

import io
import json
import random
import unicodedata
from pathlib import Path

from PIL import Image

from benchmark import catalog as cat
from benchmark.generate import add_up, div_round, make_correct, make_vendors, tax_on
from benchmark.render import draw_invoice, scan

ROOT = Path(__file__).resolve().parent.parent
SEED = "samples"
# file name, language, which vendor of that language, invoice number, what is special
SAMPLES = (
    ("INV_EN_001.pdf", "en", 0, "INV-1001", "price"),
    ("INV_EN_002.pdf", "en", 1, "INV-1002", None),
    ("INV_ES_003.pdf", "es", 0, "FAC-2025-003", None),
    ("INV_DE_004.pdf", "de", 0, "RE-2025-004", None),
    ("INV_EN_005_scan.png", "en", 2, "INV-1005", None),
    ("INV_EN_006_malformed.pdf", "en", 3, "INV-1006", "malformed"),
)
SUBJECT = {"en": "Invoice {number} for {po}", "de": "Rechnung {number} - Bestellung {po}", "es": "Factura {number} - Pedido {po}"}


def address(vendor_name: str) -> str:
    """No mail can reach a name that ends in .example (RFC 2606)."""
    word = unicodedata.normalize("NFKD", vendor_name.split(" ")[0]).encode("ascii", "ignore").decode().lower()
    return f"accounts@{word}.example"


def make_samples() -> tuple[list[dict], list[dict], list[dict]]:
    everyone = make_vendors(SEED)
    vendors, orders, samples = [], [], []
    for i, (file, lang, which, number, special) in enumerate(SAMPLES):
        vendor = {**[v for v in everyone if v["country"] == cat.COUNTRY[lang]][which], "vendor_id": f"VEND-{i + 1:03d}"}
        case = make_correct(random.Random(f"{SEED}/{i}"), lang, vendor, f"PO-{1001 + i}", boxed_first=False)
        invoice = case["invoice"]
        invoice["number"] = number
        subject = SUBJECT[lang].format(number=number, po=invoice["po_number"])
        if special == "price":  # 15% over the order, so the rules must stop it
            line = invoice["lines"][1]
            line["unit_price"] = div_round(line["unit_price"] * 115, 100)
            line["total"] = line["qty"] * line["unit_price"]
            add_up(invoice)
        if special == "malformed":  # required fields left empty, in the mail too
            invoice["number"] = invoice["currency"] = ""
            subject = f"Invoice for {invoice['po_number']}"
        assert invoice["tax"] == tax_on(invoice["net"], invoice["tax_rate"])
        vendors.append(vendor)
        orders.append(case["purchase_order"])
        samples.append({"file": file, "case": case, "meta": {
            "sender": address(vendor["vendor_name"]), "subject": subject, "received_timestamp": f"{invoice['date']}T09:00:00Z",
            "language": lang, "attachments": [file]}})
    return vendors, orders, samples


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(root: Path = ROOT / "data") -> None:
    vendors, orders, samples = make_samples()
    erp, incoming = root / "ERP_mockdata", root / "incoming"
    for folder in (erp, incoming):
        folder.mkdir(parents=True, exist_ok=True)
    write_json(erp / "vendors.json", [{k: v[k] for k in ("vendor_id", "vendor_name", "country", "currency", "iban")} for v in vendors])
    write_json(erp / "PO Records.json", [
        {"po_number": o["number"], "vendor_id": o["vendor_id"], "line_items": [
            {"item_code": x["code"], "description": x["description"], "qty": x["qty"], "unit_price": x["unit_price"] / 100,
             "currency": o["currency"]} for x in o["lines"]]} for o in orders])
    goods = {x["code"]: {"item_code": x["code"], "category": "Supplies", "uom": x["unit"], "gst_rate": o["tax_rate"]}
             for o in orders for x in o["lines"]}
    write_json(erp / "sku_master.json", [goods[code] for code in sorted(goods)])
    for sample in samples:
        pdf = draw_invoice(sample["case"])
        if sample["file"].endswith(".png"):
            picture = io.BytesIO()
            Image.open(io.BytesIO(scan(pdf, SEED, "medium"))).save(picture, "PNG", optimize=True)
            (incoming / sample["file"]).write_bytes(picture.getvalue())
        else:
            (incoming / sample["file"]).write_bytes(pdf)
        stem = sample["file"].rpartition(".")[0]
        write_json(incoming / f"{stem}.meta.json", sample["meta"])
    print(f"{len(samples)} invoices in {incoming}, records in {erp}")


if __name__ == "__main__":
    main()
