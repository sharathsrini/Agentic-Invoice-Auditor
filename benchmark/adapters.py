"""One function per system: a Case goes in, an Answer comes out.

To test your own system, write a function ``check(case) -> Answer`` and run

    python -m benchmark.run --system my_module:check --seed 1

``approve_everything`` is the shortest example. Adapters that spend money also
take a Budget; see ``gemini``.
"""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass

from benchmark import read, rules
from benchmark.dataset import REASONS, Answer, Case


# --------------------------------------------------- the two that need no key
def approve_everything(case: Case) -> Answer:
    return Answer(wrong=False)


def rules_only(case: Case) -> Answer:
    """Patterns read the text, fixed rules compare it with the records."""
    def text(path):
        return read.pdf_text(path) if path.suffix == ".pdf" else read.ocr_text(path, case.language)

    return apply_rules(text(case.invoice), text(case.delivery_note), case)


def apply_rules(invoice_text: str, note_text: str, case: Case) -> Answer:
    paid = [{**p, "total": round(p["total"] * 100)} for p in case.paid_invoices]
    found = rules.check(read.read_invoice(invoice_text), read.read_delivery_note(note_text),
                        rules.order_in_cents(case.purchase_order), case.vendors, paid, rules.limits())
    if not found:
        return Answer(wrong=False)
    return Answer(True, found[0]["reason"], found[0]["note"], extra={"row": found[0]["row"]})


# ----------------------------------------------------------- this repo's code
FIELD_REASON = {"unit_price": "price_above_tolerance", "qty": "quantity"}


def _use_records(purchase_order: dict, vendors: list[dict]) -> None:
    """Point the pipeline's ERP look-ups at this case instead of a running server."""
    import httpx

    from ai_invoice_auditor.agents import extractor_agent
    from ai_invoice_auditor.tools import business_validator

    def fetch(po_number, vendor_id, erp_base_url):
        order = purchase_order if po_number == purchase_order["po_number"] else None
        vendor = next((v for v in vendors if v["vendor_id"] == vendor_id), None)
        return tuple(httpx.Response(200, json=x) if x else httpx.Response(404) for x in (order, vendor))

    extractor_agent._vendors = vendors
    business_validator._fetch_erp_data = fetch


def _from_validation(status: str, result: dict) -> Answer:
    if status == "auto_approve":
        return Answer(wrong=False)
    first = (result.get("discrepancies") or [{}])[0]
    note = result.get("reason") or json.dumps(first)
    reason = "unknown_vendor" if str(result.get("reason", "")).startswith("Vendor lookup") else FIELD_REASON.get(first.get("field"))
    return Answer(True, reason, note)


def pipeline_checks_only(case: Case) -> Answer:
    """This repo's own checks, handed fields that were read without a mistake. No model.

    In the full pipeline these same checks decide. A model in front of them can only
    pass on what it read, so on a clean PDF it beats this by accident at most.
    """
    return pipeline_checks_only_fields(read.read_invoice(read.pdf_text(case.invoice)), case.purchase_order, case.vendors)


def pipeline_checks_only_fields(seen: dict, order: dict, vendors: list[dict]) -> Answer:
    from ai_invoice_auditor.agents.extractor_agent import _resolve_vendor_id
    from ai_invoice_auditor.tools.business_validator import business_validation_tool

    _use_records(order, vendors)
    result = business_validation_tool({
        "invoice_no": seen["number"], "po_number": seen["po_number"], "currency": seen["currency"],
        "vendor_id": _resolve_vendor_id(seen["vendor_name"], None), "total_amount": seen["total"] / 100,
        "line_items": [{"item_code": x["code"], "qty": x["qty"], "unit_price": x["unit_price"] / 100, "total": x["total"] / 100}
                       for x in seen["lines"]]})
    return _from_validation(result["status"], result)


# ------------------------------------------------------------------- spending
class BudgetReached(Exception):
    pass


@dataclass
class Budget:
    """Stops before a call that could pass the limit. The user sets all three numbers."""

    max_usd: float
    usd_per_million_in: float
    usd_per_million_out: float
    spent: float = 0.0

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.usd_per_million_in + tokens_out * self.usd_per_million_out) / 1e6

    def ask(self, most_in: int, most_out: int) -> None:
        worst = self.cost(most_in, most_out)
        if self.spent + worst > self.max_usd:
            raise BudgetReached(f"${self.spent:.4f} spent; the next call may cost ${worst:.4f}; the limit is ${self.max_usd:.2f}")

    def pay(self, tokens_in: int, tokens_out: int) -> float:
        cost = self.cost(tokens_in, tokens_out)
        self.spent += cost
        return cost


MAX_OUTPUT = 8192       # tokens per answer, thinking included
FILE_TOKENS = 8000      # a generous guess for one page sent as a file


# ------------------------------------------------ this repo's whole pipeline
_graph = None


def _pipeline_graph():
    """The five nodes that decide, in the order of the real graph. The report and
    the search index come after the decision, cost extra and change nothing here."""
    global _graph
    if _graph is None:
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.graph import END, START, StateGraph

        from ai_invoice_auditor.agents import orchestrator as o
        from ai_invoice_auditor.models.state import InvoiceState

        nodes = [("monitor_node", o.monitor_node), ("extract_node", o.extract_node), ("translate_node", o.translate_node),
                 ("data_validate_node", o.data_validate_node), ("biz_validate_node", o.business_validate_node)]
        builder = StateGraph(InvoiceState)
        for name, node in nodes:
            builder.add_node(name, node)
        for a, b in zip([START, *(n for n, _ in nodes)], [*(n for n, _ in nodes), END]):
            builder.add_edge(a, b)
        _graph = builder.compile(checkpointer=MemorySaver())
    return _graph


def pipeline(case: Case, budget: Budget) -> Answer:
    """The repo's agents with the model set in .env (Azure OpenAI or Gemini)."""
    from langchain_core.callbacks import get_usage_metadata_callback

    from ai_invoice_auditor.llm import get_llm

    _use_records(case.purchase_order, case.vendors)
    _, model, _ = get_llm()
    for name in ("max_output_tokens", "max_tokens"):
        if name in type(model).model_fields:
            setattr(model, name, MAX_OUTPUT)
    # At most two calls, extraction and translation. A page of text is far below 8,000 tokens.
    calls = 1 if case.language == "en" else 2
    budget.ask(calls * FILE_TOKENS, calls * MAX_OUTPUT)
    state = {"file_path": str(case.invoice), "meta": {"language": case.language}, "raw_text": None, "extracted": None,
             "translated": None, "validation_result": None, "report_path": None, "messages": [], "status": "new", "next": ""}
    with get_usage_metadata_callback() as used:
        end = _pipeline_graph().invoke(state, config={"configurable": {"thread_id": f"{case.id}-{time.time_ns()}"}})
    cost = budget.pay(sum(u["input_tokens"] for u in used.usage_metadata.values()),
                      sum(u["output_tokens"] for u in used.usage_metadata.values()))
    errors = [m for m in end.get("messages", []) if m.startswith("ERROR [extract_node]") or m.startswith("ERROR [translate_node]")]
    if errors:  # a failed model call is not an audit decision
        raise RuntimeError(errors[0])
    if "__interrupt__" in end:  # the pipeline stops and asks a person
        answer = _from_validation("manual_review", end["__interrupt__"][0].value)
    else:
        answer = _from_validation(end["status"], end.get("validation_result") or {})
    return Answer(answer.wrong, answer.reason, answer.note, cost)


# ----------------------------------------------------------- one hosted model
MEANING = {
    "price_above_tolerance": "a unit price is more than {price}% above the order",
    "quantity": "more units are billed than were ordered",
    "wrong_total": "a line amount, or the total, does not add up",
    "wrong_tax": "the tax rate differs from the order, or the tax amount is more than {tax}% off",
    "currency": "the currency is not the one on the order",
    "duplicate": "this order was already billed and paid",
    "unknown_vendor": "the sender is not on the vendor list",
    "bank_details": "the bank account is not the one on file",
    "not_ordered": "an item is billed that is not on the order",
    "not_delivered": "an item is billed that did not arrive, or not all of it",
    "unit_confusion": "the price of a box is charged per piece",
    "different_item": "the description is a different product from the one ordered",
}


def prompt(case: Case) -> str:
    vendor = case.purchase_order["vendor_id"]
    paid = [p for p in case.paid_invoices if p["vendor_id"] == vendor]
    listed = "\n".join(f"- {k}: {v.format(**rules.limits())}" for k, v in MEANING.items())
    return (
        "You check invoices. The first file is an invoice, the second is the delivery note.\n"
        "Compare them with the records below. At most one thing is wrong. Often nothing is.\n"
        "Other ways to write the same thing are fine: date and number formats, the order of lines, "
        "a longer legal form, other words for the same goods, pieces instead of boxes when the sums agree.\n\n"
        f"Reasons:\n{listed}\n\n"
        f"Purchase order: {json.dumps(case.purchase_order, ensure_ascii=False)}\n"
        f"Vendors: {json.dumps(case.vendors, ensure_ascii=False)}\n"
        f"Invoices already paid to this vendor: {json.dumps(paid, ensure_ascii=False)}\n\n"
        'Answer with JSON only: {"wrong": true or false, "reason": one of the reasons or null, "note": one short sentence}'
    )


def gemini(case: Case, budget: Budget) -> Answer:
    """One request per invoice to the Gemini API. Needs GEMINI_API_KEY and GEMINI_CHAT_MODEL."""
    import httpx

    text = prompt(case)
    parts = [{"text": text}]
    for path in (case.invoice, case.delivery_note):
        kind = "application/pdf" if path.suffix == ".pdf" else "image/jpeg"
        parts.append({"inline_data": {"mime_type": kind, "data": base64.b64encode(path.read_bytes()).decode()}})
    budget.ask(len(text.encode()) + 2 * FILE_TOKENS, MAX_OUTPUT)
    body = {"contents": [{"parts": parts}], "generationConfig": {"response_mime_type": "application/json", "maxOutputTokens": MAX_OUTPUT}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{os.environ['GEMINI_CHAT_MODEL']}:generateContent"
    for wait in (2, 8, 30, None):
        reply = httpx.post(url, json=body, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=300)
        if reply.status_code not in (429, 500, 502, 503) or wait is None:
            break
        time.sleep(wait)
    reply.raise_for_status()
    data = reply.json()
    used = data.get("usageMetadata", {})
    cost = budget.pay(used.get("promptTokenCount", 0), used.get("candidatesTokenCount", 0) + used.get("thoughtsTokenCount", 0))
    return parse_reply("".join(p.get("text", "") for p in data["candidates"][0].get("content", {}).get("parts", [])), cost)


def parse_reply(text: str, cost: float = 0.0) -> Answer:
    """A reply that is not the JSON asked for counts as 'approve': nobody was warned."""
    try:
        got = json.loads(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
        wrong = got["wrong"] is True
    except (ValueError, KeyError, TypeError):
        return Answer(False, None, "no usable answer", cost, {"unusable": True})
    reason = got.get("reason") if got.get("reason") in REASONS else None
    return Answer(wrong, reason if wrong else None, str(got.get("note") or ""), cost)


# name: (function, environment variables it needs, does it spend money)
SYSTEMS = {
    "approve-everything": (approve_everything, (), False),
    "rules-only": (rules_only, (), False),
    "pipeline-checks-only": (pipeline_checks_only, (), False),
    "pipeline": (pipeline, (("GEMINI_API_KEY",), ("AZURE_OPENAI_API_KEY",)), True),
    "gemini": (gemini, (("GEMINI_API_KEY", "GEMINI_CHAT_MODEL"),), True),
}
