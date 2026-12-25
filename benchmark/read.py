"""Turn the text of an invoice into fields, with patterns only. No model.

The reader looks for labels ("Rechnungsnummer", "Total due") and for item codes.
It was written next to the generator, so on clean PDFs it is a best case: a real
inbox has far more layouts than three. For scans it forgives a lost accent, a lost
space, a wrong capital and a doubled letter in the item code. Those allowances
were chosen by looking at seed 1 only.
"""

from __future__ import annotations

import re
from pathlib import Path

NUMBER = r"invoice number|invoice no\.?|our reference|rechnungsnummer|rechnung nr\S?|belegnummer|número de factura|factura n\S{0,3}|nuestra referencia|numéro de facture|facture n\S{0,2}|notre référence"
DATE = r"invoice date|date de facture|rechnungsdatum|fecha de factura|issued on|ausgestellt am|emitida el|émise le|datum|fecha|date"
ORDER = r"purchase order|po number|your order|bestellnummer|bestellung nr\S?|ihre bestellung|número de pedido|pedido n\S{0,3}|su pedido|numéro de commande|commande n\S{0,2}|votre commande"
CURRENCY = r"currency|all amounts in|währung|alle beträge in|moneda|importes en|devise|montants en"
NET = r"net amount|subtotal|sum before tax|nettobetrag|zwischensumme|summe ohne steuer|base imponible|suma sin impuestos|montant ht|sous-total|somme hors taxe"
TAX = r"(?:vat|tax|mwst\.?|ust\.?|steuer|iva|impuesto|tva|taxe)\s*(\d{1,2})\s*%"
TOTAL = r"total due|total ttc|total à payer|total a pagar|importe total|amount payable|montant dû|gesamtbetrag|rechnungsbetrag|zu zahlen|total"

MONTHS = {name: i % 12 + 1 for i, name in enumerate(
    "january february march april may june july august september october november december "
    "januar februar märz april mai juni juli august september oktober november dezember "
    "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre "
    "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split())}

MONEY = r"\d{1,3}(?:[.,' ]\d{3})*[.,]\d{2}(?!\d)|\d+[.,]\d{2}(?!\d)"
UNIT = r"pieces?|st[üu]ck|piezas?|pi[èeé]ces?|box ?of ?\d+|karton ?[àáäa&]? ?\d+|caja ?de ?\d+|carton ?de ?\d+"
SYMBOLS = {"€": "EUR", "£": "GBP", "$": "USD"}


def cents(text: str) -> int:
    return int(re.sub(r"\D", "", text))


def find_date(text: str) -> str | None:
    text = text.strip().lower()
    if m := re.match(r"(\d{4})-(\d{2})-(\d{2})", text):
        y, mo, d = m.groups()
    elif m := re.match(r"(\d{1,2})[./](\d{1,2})[./](\d{4})", text):
        d, mo, y = m.groups()
    elif (m := re.match(r"(\d{1,2})\.? (?:de )?([a-zäéûô]+) (?:de )?(\d{4})", text)) and m[2] in MONTHS:
        d, mo, y = m[1], MONTHS[m[2]], m[3]
    else:
        return None
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"


def after(label: str, text: str) -> str | None:
    """The rest of the line after 'label:'."""
    m = re.search(rf"(?:{label})\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    return m[1].strip() if m else None


def item_lines(text: str, with_money: bool) -> list[dict]:
    """Every line that holds an item code, in any of the three column orders."""
    found = []
    for line in text.splitlines():
        code = re.search(r"\bs{1,2}k{1,2}u-(\d{3})\b", line, re.IGNORECASE)
        if not code:
            continue
        amounts = list(re.finditer(MONEY, line))
        # Prices sit at the end. In French "12 1 234,50" the pattern may take a
        # price's neighbour with it, so the last two matches are used.
        body = line[:amounts[-2].start()] if with_money and len(amounts) >= 2 else line
        units = list(re.finditer(rf"(\d+)\.?\s*({UNIT})\b", body, re.IGNORECASE))
        found.append({
            "code": f"SKU-{code[1]}",
            "qty": int(units[-1][1]) if units else None,
            "unit": units[-1][2].lower() if units else None,
            "unit_price": cents(amounts[-2][0]) if with_money and len(amounts) >= 2 else None,
            "total": cents(amounts[-1][0]) if with_money and len(amounts) >= 2 else None,
        })
    return found


def read_invoice(text: str) -> dict:
    """Fields of one invoice. A field that cannot be read is None."""
    def amount_after(label):
        m = re.search(rf"^.*?(?:{label})\s*:\s*({MONEY})", text, re.IGNORECASE | re.MULTILINE)
        return m

    number, order = after(NUMBER, text), after(ORDER, text)
    currency = after(CURRENCY, text)
    code = re.search(r"\b(EUR|GBP|USD)\b", currency or "")
    iban = re.search(r"\b([A-Z]{2}\d{2}(?: ?[A-Z0-9]{2,4}){4,8})\s*$", after(r"[^\n:]*iban\)?", text) or "")
    tax = re.search(rf"{TAX}\s*:\s*({MONEY})", text, re.IGNORECASE)
    net, total = amount_after(NET), None
    for line in text.splitlines():
        if m := re.search(rf"^\s*(?:{TOTAL})\s*:\s*({MONEY})", line, re.IGNORECASE):
            total = cents(m[1])
    if not code:
        code = next((s for s in SYMBOLS if s in text), None)
    first = next((x.strip() for x in text.splitlines() if x.strip()), None)
    po = re.search(r"PO[- ](\d{4})\b", order or "")
    number = re.match(r"[A-Z]{2}-\d{2}-\d{4}\b", number or "")
    return {
        "vendor_name": first,
        "number": number[0] if number else None,
        "date": find_date(after(DATE, text) or ""),
        "po_number": f"PO-{po[1]}" if po else None,
        "currency": SYMBOLS.get(code) if isinstance(code, str) else (code[1] if code else None),
        "iban": iban[1].replace(" ", "") if iban else None,
        "lines": item_lines(text, with_money=True),
        "net": cents(net[1]) if net else None,
        "tax_rate": int(tax[1]) if tax else None,
        "tax": cents(tax[2]) if tax else None,
        "total": total,
    }


def read_delivery_note(text: str) -> list[dict]:
    return [{"code": x["code"], "qty": x["qty"]} for x in item_lines(text, with_money=False)]


# ------------------------------------------------------------- getting the text
OCR_LANGUAGE = {"en": "eng", "de": "deu", "es": "spa", "fr": "fra"}


def pdf_text(path: Path) -> str:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def ocr_text(path: Path, language: str) -> str:
    """Tesseract, told which language to expect."""
    import os
    import subprocess

    done = subprocess.run(["tesseract", str(path), "-", "-l", OCR_LANGUAGE[language], "--psm", "6"],
                          capture_output=True, check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return done.stdout.decode("utf-8")
