"""Run the browser module in Node and compare it with the Python code on all 300 invoices."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("reportlab", reason="needs the benchmark dependency group")

from benchmark import playground_data, render, score  # noqa: E402
from benchmark.dataset import REASONS, Answer  # noqa: E402
from benchmark.generate import div_round, make_set  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")


def node(script: str, data) -> dict:
    """``script`` sees the module as E and the input as d, and returns a value."""
    engine = (ROOT / "playground" / "js" / "engine.js").as_uri()
    code = f"""import * as E from {json.dumps(engine)};
let text = ''; for await (const part of process.stdin) text += part;
const d = JSON.parse(text);
console.log(JSON.stringify((() => {{ {script} }})()));"""
    done = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(data), capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def everything():
    """All 300 cases of a seed the page does not use, in the shape the page gets."""
    data = make_set(2)
    return {"limits": playground_data.rules.limits(), "vendors": data["vendors"], "paid": data["paid_invoices"],
            "rounds": [playground_data.round_of(data, c) for c in data["cases"]]}


@pytest.fixture(scope="module")
def shipped():
    return json.loads((ROOT / "playground" / "data" / "rounds.json").read_text(encoding="utf-8"))


CHECK = "return d.rounds.map(r => E.verdict(E.checkInvoice(r.read, r.delivered, r.order, d.vendors, d.paid, d.limits)));"


def test_same_verdict_on_300_clean_invoices(everything):
    want = [r["rules"]["pdf"] for r in everything["rounds"]]
    assert node(CHECK, everything) == want
    assert sum(v["wrong"] for v in want) > 150


def test_same_verdict_on_damaged_fields(everything):
    """Scans lose and change fields. Damage the clean ones at random and compare every rule that fires."""
    rng, rounds = random.Random(5), []
    for r in json.loads(json.dumps(everything["rounds"])):
        for _ in range(rng.randrange(0, 4)):
            where = rng.choice([r["read"], *r["read"]["lines"], *r["delivered"]])
            key = rng.choice([k for k in where if k not in ("lines", "code")])
            where[key] = None if rng.random() < 0.5 or not isinstance(where[key], int) else where[key] + rng.randrange(1, 9)
        rounds.append(r)
    want = []
    for r in rounds:
        found = playground_data.rules.check(r["read"], r["delivered"], r["order"], everything["vendors"], everything["paid"], everything["limits"])
        want.append([[f["reason"], f["row"]] for f in found])
    got = node("return d.rounds.map(r => E.checkInvoice(r.read, r.delivered, r.order, d.vendors, d.paid, d.limits).map(f => [f.reason, f.row]));",
               {**everything, "rounds": rounds})
    assert got == want
    assert {f[0] for w in want for f in w} >= set(REASONS) - {"unit_confusion", "different_item"} | {"unreadable"}


def test_same_score():
    rng = random.Random(1)
    truth = [{"id": str(i), "wrong": i % 3 > 0, "tricky": None, "reason": rng.choice(REASONS) if i % 3 else None} for i in range(90)]
    answers = {t["id"]: {"wrong": rng.random() < 0.6, "reason": rng.choice([t["reason"], "quantity"])} for t in truth}
    got = node("return E.score(d.truth, d.answers);", {"truth": truth, "answers": answers})
    want = score.score(truth, {k: Answer(**v) for k, v in answers.items()})
    for key, value in got.items():
        assert value == pytest.approx(want[key]), key


def test_judge_agrees_with_the_scorer(shipped):
    """A visitor who always taps the mistake gets 100%, and one who always does the opposite gets 0."""
    out = node("""const good = {}, bad = {}, outcomes = {};
      for (const r of d.rounds) {
        good[r.id] = E.judge(r.truth, r.truth.wrong ? {row: r.truth.where} : {fine: true});
        bad[r.id] = E.judge(r.truth, r.truth.wrong ? {timeout: true} : {row: 'tax'});
        outcomes[good[r.id].outcome] = 1; outcomes[bad[r.id].outcome] = 1;
      }
      const elsewhere = E.judge({wrong: true, reason: 'quantity', where: 'line:0'}, {row: 'tax'});
      const truth = d.rounds.map(r => ({id: r.id, ...r.truth}));
      return {good: E.score(truth, good), bad: E.score(truth, bad), outcomes: Object.keys(outcomes).sort(), elsewhere};""", shipped)
    n, right = out["good"]["wrong_invoices"], out["good"]["correct_invoices"]
    assert (out["good"]["caught"], out["good"]["right_reason"], out["good"]["false_alarms"]) == (n, n, 0)
    assert (out["bad"]["caught"], out["bad"]["missed"], out["bad"]["false_alarms"]) == (0, n, right)
    assert out["outcomes"] == ["caught", "correct", "false_alarm", "missed"]
    assert out["elsewhere"]["outcome"] == "wrong_place" and out["elsewhere"]["wrong"] and out["elsewhere"]["reason"] is None


def test_every_game_is_fair(shipped):
    games = node("""const out = [];
      for (const language of ['all', 'en', 'de', 'es', 'fr']) for (let seed = 0; seed < 300; seed++)
        out.push([language, E.pickRounds(d.rounds, seed, language).map(r => [r.id, r.language, r.truth.wrong, r.truth.tricky, r.truth.variant])]);
      return out;""", shipped)
    for language, rounds in games:
        assert len(rounds) == 10 and len({r[0] for r in rounds}) == 10
        assert language == "all" or {r[1] for r in rounds} == {language}
        assert sum(not r[2] for r in rounds) in (3, 4) and any(r[3] for r in rounds)
        assert rounds[0][4] in ("far", "many_more")
    assert len({tuple(r[0] for r in g[1]) for g in games if g[0] == "all"}) > 290


def test_money_looks_the_same():
    cents = [0, 5, 99, 100, 123456, 100000000, 98765432]
    for lang in ("en", "de", "es", "fr"):
        got = node(f"return d.map(c => E.money(c, '{lang}'));", cents)
        assert [g.replace("\u00a0", " ") for g in got] == [render.money(c, lang) for c in cents]


def test_sentences_quote_the_right_numbers(shipped):
    said = dict(node("return d.rounds.map(r => [r.id, E.explain(r)]);", shipped))
    for r in shipped["rounds"]:
        text, truth = said[r["id"]], r["truth"]
        assert text and "undefined" not in text and "NaN" not in text
        if truth["reason"] == "wrong_tax":
            right = div_round(r["invoice"]["net"] * r["order"]["tax_rate"], 100)
            assert render.money(right, r["language"]) in text.replace("\u00a0", " ")
        if truth["reason"] == "quantity":
            line = r["invoice"]["lines"][int(truth["where"][5:])]
            want = next(x for x in r["order"]["lines"] if x["code"] == line["code"])
            assert text == f"{want['qty']} were ordered and {line['qty']} are billed."


def test_shipped_data_is_current(shipped):
    assert json.loads(json.dumps(playground_data.make())) == shipped
