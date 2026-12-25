"""Draw the papers: PDF first, then a simulated office scan of the same page."""

from __future__ import annotations

import hashlib
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from benchmark import catalog as cat

PAPERS = ("invoice", "purchase_order", "delivery_note")
SCAN_DPI = 150
# name: (blur radius, noise, darkest shadow, largest turn in 1/100 degree, JPEG quality)
# "heavy" stands for a bad photocopy that a person can still read.
SCAN_LEVELS = {"light": (0.4, 4, 10, 40, 80), "medium": (0.7, 9, 30, 90, 60), "heavy": (1.0, 15, 55, 150, 40)}


# --------------------------------------------------------------- how values look
def money(cents: int, lang: str, style: str = "usual") -> str:
    whole, part = divmod(abs(cents), 100)
    groups = f"{whole:,}"
    if style == "other":  # a writer from somewhere else, or no grouping at all
        lang = {"en": "de", "de": "en", "es": "en", "fr": "en"}[lang]
    sep, dot = {"en": (",", "."), "de": (".", ","), "es": (".", ","), "fr": (" ", ",")}[lang]
    return groups.replace(",", sep) + dot + f"{part:02d}"


def date_text(iso: str, lang: str, style: str = "usual") -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    month = cat.MONTHS[lang][m - 1]
    if style == "iso":
        return iso
    if style == "other":
        return {"en": f"{d:02d}.{m:02d}.{y}", "de": f"{d}. {month} {y}", "es": f"{d} de {month} de {y}", "fr": f"{d} {month} {y}"}[lang]
    return {"en": f"{d} {month} {y}", "de": f"{d:02d}.{m:02d}.{y}", "es": f"{d:02d}/{m:02d}/{y}", "fr": f"{d:02d}/{m:02d}/{y}"}[lang]


# --------------------------------------------------------------------- PDF
COLUMNS = (
    ("code", "description", "qty", "unit", "price", "total"),
    ("qty", "unit", "code", "description", "price", "total"),
    ("description", "code", "qty", "unit", "price", "total"),
)
WIDTH = {"code": 56, "description": 206, "qty": 34, "unit": 70, "price": 64, "total": 65}
RIGHT = {"qty", "price", "total"}


def _table(c: Canvas, y: float, columns, head: dict, rows: list[dict]) -> float:
    x0 = 50
    c.setFillColor(HexColor("#e9ecf2"))
    c.rect(x0, y - 5, 495, 17, stroke=0, fill=1)
    c.setFillColor(HexColor("#111111"))
    for row, font in [(head, "Helvetica-Bold"), *((r, "Helvetica") for r in rows)]:
        c.setFont(font, 9)
        x = x0
        for name in columns:
            text = row[name]
            if name in RIGHT:
                c.drawRightString(x + WIDTH[name] - 8, y, text)
            else:
                c.drawString(x + 2, y, text)
            x += WIDTH[name]
        y -= 19
    c.setStrokeColor(HexColor("#999999"))
    c.line(x0, y + 10, x0 + 495, y + 10)
    return y - 8


def _canvas(buffer, title: str) -> Canvas:
    c = Canvas(buffer, pagesize=A4, invariant=1)
    c.setTitle(title)
    c.setFillColor(HexColor("#111111"))
    return c


def _finish(c: Canvas, lang: str) -> None:
    c.setFont("Helvetica-Oblique", 7.5)
    c.setFillColor(HexColor("#666666"))
    c.drawString(50, 36, cat.LABELS[lang]["fiction"])
    c.showPage()
    c.save()


def _heading(c: Canvas, name: str, address: str, title: str, layout: int = 0) -> None:
    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, 780, name)
    c.setFont("Helvetica", 9)
    c.drawString(50, 766, address)
    c.setFont("Helvetica-Bold", 17)
    if layout == 1:
        c.drawString(50, 728, title)
    else:
        c.drawRightString(545, 736, title)


def draw_invoice(case: dict) -> bytes:
    inv, lang = case["invoice"], case["language"]
    words, k = cat.LABELS[lang], inv["layout"]
    buffer = io.BytesIO()
    c = _canvas(buffer, words["invoice"])
    _heading(c, inv["vendor_name"], inv["vendor_address"], words["invoice"], k)
    buyer = cat.BUYER[lang]
    facts = [(words["number"][k], inv["number"]), (words["date"][k], date_text(inv["date"], lang, inv["date_style"])),
             (words["po"][k], inv["po_number"]), (words["currency"][k], inv["currency"])]
    address = [words["to"] + ":", *buyer]
    c.setFont("Helvetica", 9.5)
    for i in range(4):
        y = 704 - 14 * i
        c.drawString(50, y, address[i])
        c.drawString(330, y, f"{facts[i][0]}: {facts[i][1]}")

    def amount(cents: int) -> str:
        return money(cents, lang, inv["number_style"])

    rows = [{"code": x["code"], "description": x["description"], "qty": str(x["qty"]), "unit": x["unit_text"],
             "price": amount(x["unit_price"]), "total": amount(x["total"])} for x in inv["lines"]]
    y = _table(c, 624, COLUMNS[k], words["head"], rows)
    symbol = cat.SYMBOL[inv["currency"]] if inv["number_style"] == "other" else inv["currency"]
    c.setFont("Helvetica", 9.5)
    for label, value, bold in ((words["net"][k], inv["net"], False), (f"{words['tax'][k]} {inv['tax_rate']}%", inv["tax"], False),
                               (words["total"][k], inv["total"], True)):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", 10 if bold else 9.5)
        c.drawString(330, y, f"{label}:")
        c.drawRightString(537, y, f"{amount(value)} {symbol}")
        y -= 16
    c.setFont("Helvetica", 9.5)
    c.drawString(50, y - 14, f"{words['iban'][k]}: {inv['iban_text']}")
    _finish(c, lang)
    return buffer.getvalue()


def draw_order(case: dict) -> bytes:
    order, lang = case["purchase_order"], case["language"]
    words, buyer = cat.LABELS[lang], cat.BUYER[lang]
    buffer = io.BytesIO()
    c = _canvas(buffer, words["order"])
    _heading(c, buyer[0], f"{buyer[1]}, {buyer[2]}", words["order"])
    c.setFont("Helvetica", 9.5)
    for i, text in enumerate((f"{words['order_no']}: {order['number']}", f"{words['order_date']}: {date_text(order['date'], lang)}",
                              f"{words['supplier']}: {order['vendor_name']}", f"{words['currency'][0]}: {order['currency']}")):
        c.drawString(50, 704 - 14 * i, text)
    rows = [{"code": x["code"], "description": x["description"], "qty": str(x["qty"]), "unit": x["unit_text"],
             "price": money(x["unit_price"], lang), "total": money(x["total"], lang)} for x in order["lines"]]
    y = _table(c, 624, COLUMNS[0], words["head"], rows)
    c.setFont("Helvetica", 9.5)
    for label, value in ((words["net"][0], order["net"]), (f"{words['tax'][0]} {order['tax_rate']}%", order["tax"]), (words["total"][0], order["total"])):
        c.drawString(330, y, f"{label}:")
        c.drawRightString(537, y, f"{money(value, lang)} {order['currency']}")
        y -= 16
    _finish(c, lang)
    return buffer.getvalue()


def draw_delivery(case: dict) -> bytes:
    note, lang = case["delivery_note"], case["language"]
    words, buyer = cat.LABELS[lang], cat.BUYER[lang]
    buffer = io.BytesIO()
    c = _canvas(buffer, words["delivery"])
    _heading(c, note["vendor_name"], " · ".join(buyer), words["delivery"])
    c.setFont("Helvetica", 9.5)
    for i, text in enumerate((f"{words['note_no']}: {note['number']}", f"{words['note_date']}: {date_text(note['date'], lang)}",
                              f"{words['order_no']}: {note['po_number']}")):
        c.drawString(50, 704 - 14 * i, text)
    head = {**words["head"], "qty": words["received"][:9]}
    rows = [{"code": x["code"], "description": x["description"], "qty": str(x["qty"]), "unit": x["unit_text"]} for x in note["lines"]]
    _table(c, 624, ("code", "description", "qty", "unit"), head, rows)
    _finish(c, lang)
    return buffer.getvalue()


DRAW = {"invoice": draw_invoice, "purchase_order": draw_order, "delivery_note": draw_delivery}


# -------------------------------------------------------------------- scan
def page_image(pdf: bytes, dpi: int = SCAN_DPI):
    """Page one as a grey picture."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf)
    try:
        return doc[0].render(scale=dpi / 72, grayscale=True).to_pil().convert("L")
    finally:
        doc.close()


def scan_level(seed: int, case_id: str) -> str:
    levels = list(SCAN_LEVELS)
    return levels[hashlib.sha256(f"{seed}/{case_id}".encode()).digest()[0] % len(levels)]


def scan(pdf: bytes, key: str, level: str) -> bytes:
    """Turn, blur, shade and add noise, then save as JPEG. Whole-number noise keeps it repeatable."""
    from PIL import Image, ImageFilter

    blur, noise, shadow, turn, quality = SCAN_LEVELS[level]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
    page = page_image(pdf)
    page = page.rotate(int(rng.integers(-turn, turn + 1)) / 100, resample=Image.Resampling.BICUBIC, fillcolor=255)
    page = page.filter(ImageFilter.GaussianBlur(blur))
    pixels = np.asarray(page).astype(np.int32)
    height, width = pixels.shape
    ramp = np.arange(width, dtype=np.int32) * int(rng.integers(0, shadow + 1)) // width
    if rng.integers(0, 2):
        ramp = ramp[::-1]
    pixels = pixels * 215 // 255 + 30 - ramp[None, :] + rng.integers(-noise, noise + 1, size=(height, width), dtype=np.int32)
    out = io.BytesIO()
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(out, "JPEG", quality=quality, dpi=(SCAN_DPI, SCAN_DPI))
    return out.getvalue()


# --------------------------------------------------------------------- set
def render_case(case: dict, seed: int, scans: bool = True) -> dict[str, bytes]:
    files = {}
    level = scan_level(seed, case["id"])
    for paper in PAPERS:
        pdf = DRAW[paper](case)
        files[f"{paper}.pdf"] = pdf
        if scans:
            files[f"{paper}_scan.jpg"] = scan(pdf, f"{seed}/{case['id']}/{paper}", level)
    return files


def _write_case(job) -> dict[str, str]:
    case, seed, folder, scans = job
    folder = Path(folder) / case["id"]
    folder.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, data in render_case(case, seed, scans).items():
        (folder / name).write_bytes(data)
        digests[f"{case['id']}/{name}"] = hashlib.sha256(data).hexdigest()
    return digests


def render_set(data: dict, out: Path, scans: bool = True) -> int:
    jobs = [(case, data["seed"], str(out / "cases"), scans) for case in data["cases"]]
    digests = {}
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for part in pool.map(_write_case, jobs, chunksize=8):
            digests |= part
    (out / "manifest.json").write_text(json.dumps(digests, indent=0, sort_keys=True) + "\n")
    return len(digests)
