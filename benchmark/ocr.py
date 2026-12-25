"""Text of the simulated scans, read by Tesseract and kept in the repo.

Reading 600 pages takes minutes, and another Tesseract build may read a smudge
differently. So the text is recorded once per seed in ``benchmark/recorded/``.
The key of each page is made from everything that shapes its picture. If any of
that changes, the key no longer fits and the page is drawn and read again. A test
also draws a sample of pages again and compares them with the recording.

    python -m benchmark.ocr --seeds 1 2 3 4 5      # record again
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmark import read, render

FOLDER = Path(__file__).parent / "recorded"
PAGES = ("invoice", "delivery_note")
_loaded: dict[int, dict[str, str]] = {}


def page_key(pdf: bytes, seed: int, case_id: str, paper: str, language: str) -> str:
    level = render.SCAN_LEVELS[render.scan_level(seed, case_id)]
    how = json.dumps([seed, case_id, paper, language, render.SCAN_DPI, level]).encode()
    return hashlib.sha256(pdf + how).hexdigest()[:20]


def read_scan(pdf: bytes, seed: int, case_id: str, paper: str, language: str) -> str:
    """Draw the scan and read it now, without the recording."""
    picture = render.scan(pdf, f"{seed}/{case_id}/{paper}", render.scan_level(seed, case_id))
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        f.write(picture)
        f.flush()
        return read.ocr_text(Path(f.name), language)


def recorded(seed: int) -> dict[str, str]:
    if seed not in _loaded:
        path = FOLDER / f"ocr-seed-{seed}.json.gz"
        _loaded[seed] = json.loads(gzip.decompress(path.read_bytes())) if path.exists() else {}
    return _loaded[seed]


def scan_text(pdf: bytes, seed: int, case_id: str, paper: str, language: str) -> str:
    text = recorded(seed).get(page_key(pdf, seed, case_id, paper, language))
    return read_scan(pdf, seed, case_id, paper, language) if text is None else text


def _read_job(job) -> str:
    return read_scan(*job)


def record(seed: int) -> Path:
    from benchmark.generate import make_set

    jobs = []
    for case in make_set(seed)["cases"]:
        for paper in PAGES:
            jobs.append((render.DRAW[paper](case), seed, case["id"], paper, case["language"]))
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        texts = pool.map(_read_job, jobs, chunksize=10)
        found = {page_key(*job): text for job, text in zip(jobs, texts)}
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / f"ocr-seed-{seed}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(found, ensure_ascii=False, sort_keys=True).encode(), mtime=0))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    for s in ap.parse_args().seeds:
        print(record(s))
