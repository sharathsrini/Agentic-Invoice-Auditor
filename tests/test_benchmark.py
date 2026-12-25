"""Tests of the benchmark: generator, checker, rules, scorer, adapters.

Formulas are compared with an independent answer (exact fractions, a brute-force
search, a different algorithm), never with saved output.
"""

import copy
import dataclasses
import hashlib
import json
import logging
import random
import re
import shutil
import statistics
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

import pytest

pytest.importorskip("reportlab", reason="needs the benchmark dependency group")

from benchmark import adapters, checker, generate, ocr, read, render, rules, run, score  # noqa: E402
from benchmark.dataset import REASONS, Answer, load_answers, load_cases  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def data():
    return generate.make_set(1)


@pytest.fixture(scope="session")
def folder(data, tmp_path_factory):
    """Seed 1 on disk, PDFs only."""
    out = tmp_path_factory.mktemp("set")
    generate.write_records(data, out)
    render.render_set(data, out, scans=False)
    return out


# ------------------------------------------------------------- formulas
def test_rounding_against_decimal():
    rng = random.Random(0)
    for _ in range(5000):
        net, rate = rng.randrange(1, 10**7), rng.randrange(1, 28)
        exact = (Decimal(net) * rate / 100).quantize(Decimal(1), ROUND_HALF_UP)
        assert generate.tax_on(net, rate) == int(exact)


def test_iban_check_digits_against_brute_force():
    """Try all 97 possible values with a digit-by-digit remainder instead of a big integer."""
    def remainder(text):
        r = 0
        for ch in text[4:] + text[:4]:
            for d in str(int(ch, 36)):
                r = (r * 10 + int(d)) % 97
        return r

    rng = random.Random(0)
    for country in ("GB", "DE", "ES", "FR"):
        iban = generate.make_iban(rng, country)
        fits = [f"{k:02d}" for k in range(2, 99) if remainder(country + f"{k:02d}" + iban[4:]) == 1]
        assert fits == [iban[2:4]]
    # Published examples from the IBAN registry's documentation.
    assert generate.iban_check_digits("GB", "WEST12345698765432") == "82"
    assert generate.iban_check_digits("DE", "370400440532013000") == "89"


def test_tolerance_against_fractions():
    rng = random.Random(0)
    for _ in range(5000):
        want, percent = rng.randrange(1, 5000), rng.choice((0, 2, 5))
        got = max(0, want + rng.randrange(-want // 10 - 2, want // 10 + 3))
        assert rules.off_by_more(got, want, percent) == (abs(Fraction(got, want) - 1) > Fraction(percent, 100))
    assert not rules.off_by_more(105, 100, 5)  # exactly on the limit is allowed
    assert rules.off_by_more(106, 100, 5)


def test_limits_come_from_the_rules_file():
    text = (ROOT / "config" / "rules.yaml").read_text(encoding="utf-8")
    for name, key in (("price", "price_difference_percent"), ("quantity", "quantity_difference_percent"), ("tax", "tax_difference_percent")):
        assert rules.limits()[name] == int(re.search(rf"{key}:\s*(\d+)", text)[1])


def test_wilson_against_a_search():
    """The interval's ends are where (p_hat - p)^2 = z^2 p (1 - p) / n. Find them by bisection."""
    z = statistics.NormalDist().inv_cdf(0.975)

    def end(hits, n, low, high):
        f = lambda p: (hits / n - p) ** 2 - z * z * p * (1 - p) / n  # noqa: E731
        rising = f(high) > f(low)
        for _ in range(200):
            mid = (low + high) / 2
            low, high = (low, mid) if (f(mid) > 0) == rising else (mid, high)
        return (low + high) / 2

    for hits, n in ((6, 100), (176, 200), (1, 3), (50, 100), (99, 100)):
        lo, hi = score.wilson(hits, n)
        assert lo == pytest.approx(end(hits, n, 0.0, hits / n), abs=1e-9)
        assert hi == pytest.approx(end(hits, n, hits / n, 1.0), abs=1e-9)
    assert score.wilson(0, 100)[0] == pytest.approx(0.0) and score.wilson(100, 100)[1] == pytest.approx(1.0)


def test_spread_against_the_definition():
    values = [0.1, 0.4, 0.35, 0.8]
    s = score.spread(values)
    mean = sum(map(Fraction, values)) / 4
    assert s["mean"] == pytest.approx(float(mean))
    assert s["sd"] ** 2 == pytest.approx(float(sum((Fraction(v) - mean) ** 2 for v in values) / 3))
    assert (s["low"], s["high"], s["runs"]) == (0.1, 0.8, 4)


def test_spending_limit_holds():
    budget = adapters.Budget(max_usd=1.0, usd_per_million_in=2.0, usd_per_million_out=10.0)
    assert budget.cost(1_000_000, 100_000) == pytest.approx(3.0)
    calls = 0
    with pytest.raises(adapters.BudgetReached):
        while True:
            budget.ask(10_000, 8_000)       # worst case 0.10
            budget.pay(10_000, 8_000)
            calls += 1
    assert calls == 10 and budget.spent <= 1.0 + 1e-9


# ------------------------------------------------------------ generator
def test_set_has_the_promised_shape(data):
    answers = [c["answer"] for c in data["cases"]]
    assert len(answers) == 300 and sum(a["wrong"] for a in answers) == 200
    assert sum(bool(a["tricky"]) for a in answers) == 33
    kinds = Counter(a["reason"] for a in answers if a["wrong"])
    assert set(kinds) == set(REASONS) and set(kinds.values()) <= {16, 17}
    for lang in ("en", "de", "es", "fr"):
        mine = [c["answer"] for c in data["cases"] if c["language"] == lang]
        assert (len(mine), sum(a["wrong"] for a in mine)) == (75, 50)


def test_same_seed_same_files(data):
    again = generate.make_set(1)
    assert again == data
    assert generate.make_set(2) != data
    case = data["cases"][0]
    a, b = render.render_case(case, 1), render.render_case(again["cases"][0], 1)
    assert a == b and len(a) == 6


def test_files_match_the_recorded_fingerprints(data):
    """The same bytes on every machine: PDFs of twelve cases, and the grey values of their scans."""
    want = json.loads((ROOT / "benchmark" / "recorded" / "fingerprints.json").read_text())
    assert fingerprints(data) == want


def fingerprints(data) -> dict:
    out = {}
    for case in data["cases"][:12]:
        for name, content in render.render_case(case, 1).items():
            out[f"{case['id']}/{name}"] = hashlib.sha256(content).hexdigest()
    return out


def test_names_and_accounts_cannot_be_real(data):
    for vendor in data["vendors"]:
        assert re.match(r"(GB\d\dDEMO000000|DE\d\d0{8}|ES\d\d0{10}|FR\d\d0{10})", vendor["iban"])
        assert checker.iban_ok(vendor["iban"])


# -------------------------------------------------------------- checker
def test_checker_finds_exactly_the_stated_error(folder):
    results = checker.check_set(folder)
    assert len(results) == 300
    assert [(i, stated, faults) for i, stated, faults, _ in results if stated != faults] == []


def test_tricky_cases_are_tricky(folder, data):
    about = {case_id: facts for case_id, _, _, facts in checker.check_set(folder)}
    for case in data["cases"]:
        facts, trick = about[case["id"]], case["answer"]["tricky"]
        if not case["answer"]["wrong"]:
            assert (facts["price_gap"] > 0) == (trick == "price_inside")
            assert facts["other_unit"] == (trick == "other_unit")
            assert facts["other_words"] == (trick == "wording")
            if trick == "price_inside":
                assert Fraction(3, 100) < facts["price_gap"] <= Fraction(5, 100)
            if trick == "tax_inside":
                assert Fraction(5, 1000) < facts["tax_gap"] <= Fraction(2, 100)


@pytest.mark.parametrize("kind", generate.ERRORS)
def test_checker_notices_a_second_error(kind, data, tmp_path):
    """Plant one more error in a case that already has one. The checker must object."""
    other = "currency" if kind != "currency" else "bank_details"
    twice = copy.deepcopy(data)
    case = next(c for c in twice["cases"] if c["answer"]["reason"] == kind)
    vendor = next(v for v in twice["vendors"] if v["vendor_id"] == case["vendor_id"])
    generate.plant(random.Random(0), case, vendor, [], other, generate.ERRORS[other][0])
    twice["cases"] = [case]
    generate.write_records(twice, tmp_path)
    render.render_set(twice, tmp_path, scans=False)
    (_, stated, faults, _), = checker.check_set(tmp_path)
    assert stated < faults and other in {k for k, _ in faults}


# --------------------------------------------------------------- scorer
def test_scorer_on_two_extremes(folder):
    truth = load_answers(folder)
    perfect = {t["id"]: Answer(t["wrong"], t["reason"]) for t in truth}
    s = score.score(truth, perfect)
    assert (s["caught"], s["missed"], s["false_alarms"], s["right_reason"]) == (200, 0, 0, 200)
    backwards = {t["id"]: Answer(not t["wrong"], "quantity") for t in truth}
    s = score.score(truth, backwards)
    assert (s["caught"], s["missed"], s["false_alarms"], s["right_reason"]) == (0, 200, 100, 0)


def test_scorer_against_a_recount():
    rng = random.Random(3)
    truth = [{"id": str(i), "wrong": rng.random() < 0.6, "tricky": None} for i in range(200)]
    for t in truth:
        t["reason"] = rng.choice(REASONS) if t["wrong"] else None
    answers = {t["id"]: Answer(w := rng.random() < 0.5, rng.choice(REASONS[:3]) if w else None, cost_usd=0.01) for t in truth}
    s = score.score(truth, answers)
    pairs = Counter((t["wrong"], answers[t["id"]].wrong) for t in truth)
    assert (s["caught"], s["missed"], s["false_alarms"]) == (pairs[True, True], pairs[True, False], pairs[False, True])
    assert s["right_reason"] == len([1 for t in truth if t["wrong"] and answers[t["id"]] == Answer(True, t["reason"], cost_usd=0.01)])
    assert s["cost_usd"] == pytest.approx(2.0)
    assert sum(k["caught"] for k in s["by_kind"].values()) == s["caught"]


# ------------------------------------------------------- reader and rules
def test_reader_gets_every_field_of_every_clean_pdf(folder, data):
    for case, desk in zip(data["cases"], load_cases(folder)):
        want, got = case["invoice"], read.read_invoice(read.pdf_text(desk.invoice))
        for key in ("vendor_name", "number", "date", "currency", "iban", "net", "tax_rate", "tax", "total"):
            assert got[key] == want[key], (case["id"], key)
        assert got["po_number"] == want["po_number"].replace(" ", "-")
        assert [(x["code"], x["qty"], x["unit_price"], x["total"]) for x in got["lines"]] == [
            (x["code"], x["qty"], x["unit_price"], x["total"]) for x in want["lines"]]
        note = read.read_delivery_note(read.pdf_text(desk.delivery_note))
        assert note == [{"code": x["code"], "qty": x["qty"]} for x in case["delivery_note"]["lines"]]


def test_a_system_never_sees_the_answer(folder, data):
    """Neither the case object nor any file it points to may name the planted error."""
    for desk in load_cases(folder)[:50]:
        assert {f.name for f in dataclasses.fields(desk)}.isdisjoint({"answer", "wrong", "reason", "tricky", "where"})
        assert desk.invoice.parent.name == desk.id and not any(r in str(desk.invoice.name) for r in REASONS)


def test_recorded_scans_can_be_read_again(data):
    """Draw and read twelve pages again. Tesseract may differ in a character between builds, not in the gist."""
    if not shutil.which("tesseract"):
        pytest.skip("tesseract is not installed")
    from difflib import SequenceMatcher

    for case in data["cases"][:12]:
        if render.scan_level(1, case["id"]) == "heavy":
            continue
        pdf = render.DRAW["invoice"](case)
        key = ocr.page_key(pdf, 1, case["id"], "invoice", case["language"])
        old, new = ocr.recorded(1)[key], ocr.read_scan(pdf, 1, case["id"], "invoice", case["language"])
        assert SequenceMatcher(None, old, new, autojunk=False).ratio() > 0.97


def test_every_scan_is_recorded():
    for seed in (1, 2, 3, 4, 5):
        assert len(ocr.recorded(seed)) == 600
        case = generate.make_set(seed)["cases"][123]
        assert ocr.page_key(render.DRAW["invoice"](case), seed, case["id"], "invoice", case["language"]) in ocr.recorded(seed)


# ------------------------------------------------------------- adapters
def test_recorded_runs_are_repeatable(folder):
    """The committed result files hold what the code gives today."""
    truth, cases = load_answers(folder), load_cases(folder)
    for name in ("approve-everything", "rules-only"):
        answers = {c.id: adapters.SYSTEMS[name][0](c) for c in cases}
        fresh = json.loads(json.dumps(score.score(truth, answers)))
        kept = json.loads((ROOT / "benchmark" / "results" / f"{name}-seed-1-pdf.json").read_text(encoding="utf-8"))["score"]
        for key in set(fresh) - {"seconds", "seconds_per_invoice"}:
            assert fresh[key] == kept[key], (name, key)


def test_paid_systems_need_a_key_and_a_limit(folder, tmp_path, monkeypatch, capsys):
    for key in ("GEMINI_API_KEY", "GEMINI_CHAT_MODEL", "AZURE_OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    args = ["run", "--set", str(folder), "--out", str(tmp_path / "r")]
    for name in ("gemini", "pipeline"):
        monkeypatch.setattr("sys.argv", [*args, "--system", name, "--max-usd", "1"])
        assert run.main() == 2 and "was not run: set" in capsys.readouterr().out
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("GEMINI_CHAT_MODEL", "x")
    monkeypatch.setattr("sys.argv", [*args, "--system", "gemini"])
    assert run.main() == 2 and "--max-usd" in capsys.readouterr().out
    assert not (tmp_path / "r").exists()


def test_gemini_adapter_with_a_stand_in(folder, monkeypatch):
    """No network: a fake reply checks the request, the cost and the parsing."""
    import httpx

    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    monkeypatch.setenv("GEMINI_CHAT_MODEL", "some-model")
    seen = {}

    def post(url, json, headers, timeout):
        seen.update(url=url, body=json, headers=headers)
        text = '{"wrong": true, "reason": "quantity", "note": "too many"}'
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "candidates": [{"content": {"parts": [{"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 400}})

    monkeypatch.setattr(httpx, "post", post)
    case, budget = load_cases(folder)[0], adapters.Budget(5.0, 1.0, 10.0)
    answer = adapters.gemini(case, budget)
    assert answer == Answer(True, "quantity", "too many", pytest.approx(0.006))
    assert "secret-key" not in seen["url"] and seen["url"].endswith("models/some-model:generateContent")
    sent = seen["body"]["contents"][0]["parts"]
    assert [p["inline_data"]["mime_type"] for p in sent[1:]] == ["application/pdf"] * 2
    assert case.purchase_order["po_number"] in sent[0]["text"]
    with pytest.raises(adapters.BudgetReached):
        adapters.gemini(case, adapters.Budget(0.01, 1.0, 10.0))


def test_replies_that_are_not_json_do_not_count_as_a_catch():
    assert adapters.parse_reply("I think it is wrong").wrong is False
    assert adapters.parse_reply('```json\n{"wrong": true, "reason": "quantity"}\n```') == Answer(True, "quantity")
    assert adapters.parse_reply('{"wrong": true, "reason": "made up"}') == Answer(True, None)
    assert adapters.parse_reply('{"wrong": false, "reason": "quantity"}').reason is None


def test_own_checks_see_only_price_and_quantity(folder):
    logging.disable(logging.WARNING)
    truth = {t["id"]: t for t in load_answers(folder)}
    caught = Counter(truth[c.id]["reason"] for c in load_cases(folder) if adapters.pipeline_checks_only(c).wrong)
    logging.disable(logging.NOTSET)
    for kind in ("wrong_total", "wrong_tax", "currency", "duplicate", "bank_details", "not_ordered", "not_delivered", "different_item"):
        assert caught[kind] == 0
    assert caught["price_above_tolerance"] == caught["quantity"] == 17


def test_pipeline_adapter_with_a_stand_in_model(folder, monkeypatch):
    """The real agents run; only the model is replaced, by one that reads without a mistake."""
    pytest.importorskip("langgraph", reason="needs the full project")
    pytest.importorskip("langchain_google_genai")
    from langchain_core.outputs import ChatGeneration, LLMResult
    from langchain_core.messages import AIMessage

    from ai_invoice_auditor import llm
    from ai_invoice_auditor.models.invoice import ExtractedInvoiceHeader, ExtractedLineItem, TranslationResult

    class Model:
        model_fields = {}

        def with_structured_output(self, schema):
            self.schema = schema
            return self

        def invoke(self, text):
            from langchain_core.callbacks.manager import CallbackManager

            manager = CallbackManager.configure(inheritable_callbacks=None)
            for m in manager.on_chat_model_start({}, [[]]):
                message = AIMessage("", usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
                                    response_metadata={"model_name": "stand-in"})
                m.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
            if self.schema is TranslationResult:
                return TranslationResult(original_text=text, translated_text=text, source_language="de", translation_confidence=0.99)
            got = read.read_invoice(text.split("\n\n", 1)[1])
            return ExtractedInvoiceHeader(
                invoice_no=got["number"], invoice_date=got["date"], po_number=got["po_number"], vendor_id=got["vendor_name"],
                currency=got["currency"], total_amount=got["total"] / 100,
                line_items=[ExtractedLineItem(item_code=x["code"], qty=x["qty"], unit_price=x["unit_price"] / 100, total=x["total"] / 100) for x in got["lines"]])

    monkeypatch.setattr(llm, "get_llm", lambda: ("stand-in", Model(), None))
    truth, cases = {t["id"]: t for t in load_answers(folder)}, load_cases(folder)
    budget = adapters.Budget(10.0, 1.0, 10.0)
    # po_style is left out: the pipeline cannot read an order number without its dash from the text.
    some = [c for c in cases if truth[c.id]["tricky"] != "po_style"][:40]
    for case in some:
        answer = adapters.pipeline(case, budget)
        own = adapters.pipeline_checks_only(case)
        assert (answer.wrong, answer.reason) == (own.wrong, own.reason), case.id
        assert answer.cost_usd == pytest.approx(0.002 if case.language == "en" else 0.004)
