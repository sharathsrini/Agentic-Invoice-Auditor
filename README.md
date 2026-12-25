<p align="center"><a href="https://sharathsrini.github.io/invoices/"><img src="assets/page.gif" width="100%" alt="An invoice beside its purchase order. The player taps the line that is wrong, and the page says what the rules did."></a></p>

<h1 align="center">Can you spot the wrong invoice?</h1>

<p align="center"><b><a href="https://sharathsrini.github.io/invoices/">Play ten rounds</a></b>: 20 seconds each, against plain rules.</p>

<p align="center"><a href="https://github.com/sharathsrini/Agentic-Invoice-Auditor/actions/workflows/run.yml"><img src="https://github.com/sharathsrini/Agentic-Invoice-Auditor/actions/workflows/run.yml/badge.svg" alt="Tests"></a></p>

Many benchmarks measure how well text is read from an invoice. This one measures whether the mistake is caught, and how often a correct invoice is stopped for nothing.

It has 300 made-up invoices in English, German, Spanish and French, each with a purchase order and a delivery note, as PDF and as a simulated scan. 100 are correct, and 33 of those look odd on purpose. 200 hold exactly one planted error, from 12 kinds.

## Results

Set 1, 300 invoices. False alarms stand next to catches, because a system that stops everything catches everything.

<!-- limits:results -->
| System | Input | Caught, of 200 | False alarms, of 100 | Missed | Right reason, of those caught | Cost | Time per invoice |
|---|---|---|---|---|---|---|---|
| Approve everything | clean PDF | 0 | 0 | 200 | 0 of 0 | $0.00 | under 0.01 s |
| Rules only | clean PDF | 176 | 6 | 24 | 168 of 176 | $0.00 | 0.04 s |
| Rules only | scan | 184 | 21 | 16 | 160 of 184 | $0.00 | 0.98 s |
| This repo's pipeline | | pending | pending | pending | pending | pending | pending |
| One hosted model (Gemini) | | pending | pending | pending | pending | pending | pending |
<!-- /limits:results -->

"Pending" means that no run exists: no model key was available, so there is no score to show. "Right reason" means that the system also named the planted error. The rules start from [`config/rules.yaml`](config/rules.yaml) and add look-ups in the vendor list, the paid invoices and the delivery note. Time is from one computer with four cores and will differ on yours.

Read the rules row as a best case. The program that reads the text was written for these three page layouts, by the same author as the invoices.

## Where it breaks

<!-- limits:runs -->
Every number here comes from 5 runs of 300 invoices, seeds 1 to 5. `4% (3% to 6%)` means: the average over the seeds is 4%, the lowest seed gave 3% and the highest 6%.
<!-- /limits:runs -->

[`examples/limits.py`](examples/limits.py) works all of them out, and a test fails if this page says something else.

**The unexpected one.** <!-- limits:surprise -->
Worse input catches **more**: 92% (every seed) on scans against 88% (every seed) on clean PDFs. On scans the rules even stop 27 of 80 invoices with a different item under the same code, which they cannot see at all. None of those 27 was stopped for the right reason: a misread character set off some other rule. Count only catches with the right reason, and scans fall to 76% (74% to 80%) against 84% (every seed). A catch rate on its own would have called the scanner an improvement.
<!-- /limits:surprise -->

**What rules cannot catch**

<!-- limits:blind -->
- **A different item under the same code:** 0 of 80 caught, 0% (every seed). The rules compare codes and never read the description.
- **A price per box, billed as a price per piece, with the box count left alone:** 0 of 40 caught, 0% (every seed). Every number matches the order, and only the word for the unit is different.
- **The same mix-up, but with pieces in the quantity column:** 40 of 40 caught, 100% (every seed), and the right reason was given 0 times. The rule sees a wrong quantity, so it asks the wrong question of the supplier.
<!-- /limits:blind -->

<!-- limits:kinds -->
| Planted error | Cases | Rules, clean PDF | Rules, scan | This repo's own checks |
|---|---|---|---|---|
| Price above tolerance | 85 | 100% (every seed) | 100% (every seed) | 100% (every seed) |
| Quantity | 85 | 100% (every seed) | 100% (every seed) | 100% (every seed) |
| Wrong total | 85 | 100% (every seed) | 100% (every seed) | 0% (every seed) |
| Wrong tax | 85 | 100% (every seed) | 100% (every seed) | 0% (every seed) |
| Swapped currency | 85 | 100% (every seed) | 100% (every seed) | 0% (every seed) |
| Duplicate invoice | 85 | 100% (every seed) | 100% (every seed) | 0% (every seed) |
| Unknown vendor | 85 | 100% (every seed) | 98% (94% to 100%) | 46% (41% to 53%) |
| Changed bank details | 85 | 100% (every seed) | 100% (every seed) | 0% (every seed) |
| Item never ordered | 80 | 100% (every seed) | 100% (every seed) | 0% (every seed) |
| Item not delivered | 80 | 100% (every seed) | 100% (every seed) | 0% (every seed) |
| Box price charged per piece | 80 | 50% (every seed) | 72% (62% to 81%) | 50% (every seed) |
| Different item under the same code | 80 | 0% (every seed) | 34% (25% to 44%) | 0% (every seed) |
<!-- /limits:kinds -->

**Scans against clean PDFs**

<!-- limits:scans -->
| Input | Invoices | Caught | False alarms | Right reason, of those caught |
|---|---|---|---|---|
| Clean PDF | 1500 | 88% (every seed) | 4% (3% to 6%) | 95% (every seed) |
| All scans | 1500 | 92% (every seed) | 32% (21% to 41%) | 82% (81% to 87%) |
| Light scan | 534 | 90% (89% to 91%) | 19% (12% to 32%) | 92% (89% to 97%) |
| Medium scan | 521 | 91% (89% to 93%) | 18% (8% to 31%) | 92% (88% to 96%) |
| Heavy scan | 445 | 97% (93% to 99%) | 67% (57% to 83%) | 62% (56% to 75%) |

Of the 159 false alarms on scans, 63 say that a field could not be read. The other 96 accuse the supplier of something, because one misread character looks like a planted error.

The reader was adjusted while looking at the scans of seed 1. There it raises 21% false alarms. On the four seeds it had not seen, it raises 34% (26% to 41%). Trust the second number.
<!-- /limits:scans -->

**By language**

<!-- limits:language -->
| Language | Caught, clean PDF | False alarms, clean PDF | Caught, scan | False alarms, scan |
|---|---|---|---|---|
| English | 88% (86% to 88%) | 3% (0% to 4%) | 96% (94% to 98%) | 28% (16% to 36%) |
| German | 88% (86% to 90%) | 6% (0% to 12%) | 91% (90% to 92%) | 31% (12% to 52%) |
| Spanish | 89% (86% to 92%) | 4% (0% to 8%) | 93% (90% to 96%) | 34% (28% to 40%) |
| French | 87% (86% to 90%) | 5% (0% to 12%) | 90% (88% to 92%) | 34% (20% to 56%) |

Each seed has only 25 correct invoices per language, so one invoice moves a false-alarm rate by 4 points. The ranges overlap: this does not show that one language is harder than another.
<!-- /limits:language -->

**False alarms on correct invoices**

<!-- limits:alarms -->
On the 100 correct invoices of a set, the rules raise 4% (3% to 6%) false alarms on clean PDFs and 32% (21% to 41%) on scans.

| Correct invoice with | Cases | False alarms, clean PDF | False alarms, scan |
|---|---|---|---|
| A price just inside the 5% | 15 | 0 | 0 |
| Tax just inside the 2% | 15 | 0 | 5 |
| Billed in pieces, ordered in boxes, same money | 15 | 15 | 15 |
| Company name written another way | 15 | 7 | 12 |
| Date written another way | 15 | 0 | 4 |
| Numbers written another way | 15 | 0 | 6 |
| Bank account spaced another way | 15 | 0 | 5 |
| Order number written another way | 15 | 0 | 6 |
| Lines in another order | 15 | 0 | 4 |
| Looks like an earlier paid invoice | 15 | 0 | 5 |
| Item described in other words | 15 | 0 | 2 |
| Nothing special | 335 | 0 | 95 |
<!-- /limits:alarms -->

The box-and-piece alarms come from comparing a price per piece with a price per box without converting. The name alarms come from an exact comparison: "Ltd" and "Limited" are different words to the rules.

**The checks already in this repo**

<!-- limits:own -->
With every field read perfectly, the checks that the pipeline in this repo runs itself catch 25% (24% to 26%) of the wrong invoices, with 4% (3% to 5%) false alarms. They compare price, quantity and vendor name. They do not look at the bank account, the currency, the sums, earlier payments or the delivery note. A model in front of them can add to this, and that has not been measured yet.
<!-- /limits:own -->

**What this does not show.** The invoices are simulated. Real ones have more layouts, handwriting, stamps and several pages. Every wrong invoice here has one error, and two thirds are wrong, which is far more than in real post.

## Test your own system

Write one function. It gets a case and returns an answer:

```python
# my_check.py
from benchmark.dataset import Answer

def check(case):
    # case.invoice and case.delivery_note are paths to a PDF (or a JPEG with --scans)
    # case.purchase_order, case.vendors and case.paid_invoices are the buyer's records
    return Answer(wrong=True, reason="wrong_total", cost_usd=0.0)
```

```bash
uv sync --group benchmark
uv run python -m benchmark.generate --seed 1                       # 300 cases, same files every time
uv run python -m benchmark.run --system my_check:check --seed 1    # add --scans for the scans
```

The reasons it may give are in [`benchmark/dataset.py`](benchmark/dataset.py). The answers to the cases are in a separate file that your function is never handed.

Two adapters for models are ready: `pipeline` (this repo) and `gemini` (one hosted model). They run only if a key is in the environment and you set a limit and your prices:

```bash
uv run python -m benchmark.run --system gemini --seed 1 \
    --max-usd 2 --usd-per-million-in <price> --usd-per-million-out <price>
```

A run that hits the limit stops, keeps what it has, and stays out of the table above. Neither adapter has been run against a real model yet.

How the set is kept honest: a separate checker, [`benchmark/checker.py`](benchmark/checker.py), reads the finished PDFs again without using the generator, and confirms that each case holds the stated error and nothing else. Scans need Tesseract with English, German, Spanish and French. The text it read is recorded in `benchmark/recorded/`, so that the numbers above do not change with its version.

To run the page on your own computer: `python3 -m http.server --directory playground`.

---

## The pipeline in this repo

<p align="center"><img src="assets/banner.svg" width="100%" alt="Agentic Invoice Auditor: Multilingual invoices read, checked against the ERP and explained"></p>

Accounts teams get invoices as PDFs, Word files and phone scans, in several languages, and someone has to check each line against the purchase order. This project hands that job to a team of AI agents. They pick up new invoices, pull out the fields, translate German and Spanish into English, check every line against an ERP, flag what does not match, and write an audit report. Anything doubtful stops for a person to approve in a Streamlit app, and you can ask questions about every invoice processed so far.

<table>
<tr><td width="100%" align="center"><img src="ai_invoice_auditor_architecture_3x.png" width="100%" alt="System architecture"><br><sub>System architecture</sub></td></tr>
</table>

### How it runs

```mermaid
flowchart LR
    IN["data/incoming/<br/>PDF · DOCX · PNG"] --> M["Monitor<br/>agent"]
    M --> E["Extractor<br/>pdfplumber · docx · OCR"]
    E --> T["Translator<br/>DE / ES → EN<br/>with confidence"]
    T --> D["Data validator<br/>required fields · types"]
    D --> B["Business validator<br/>vs ERP purchase orders<br/>rules.yaml"]
    B -->|clean| R["Reporter<br/>HTML audit report"]
    B -->|mismatch| H{{"Human review<br/>Streamlit"}}
    H -->|approve / edit| R
    R --> V[("ChromaDB")]
    V --> Q["RAG Q&A<br/>index → retrieve → rank<br/>→ answer → self-check"]
```

A LangGraph supervisor runs the agents as nodes over one shared, typed state, and pauses the graph with `interrupt()` when a person needs to decide. Every tool is also served through a **FastMCP** server, so agents discover their tools at run time; if the server is down they fall back to calling the functions directly.

### What is in it

| Part | Built with |
|---|---|
| Orchestration | LangGraph supervisor, checkpointing, human-in-the-loop interrupts |
| Models | Azure OpenAI, or Gemini for local runs |
| Reading invoices | pdfplumber, python-docx, Tesseract OCR, Pydantic v2 models |
| Rules | [`config/rules.yaml`](config/rules.yaml): required fields, types, price and quantity tolerances |
| ERP | FastAPI mock with vendors and purchase orders |
| Tools | FastMCP server, `langchain-mcp-adapters` client |
| RAG | ChromaDB, five agents: index, retrieve, rank, generate, and an LLM-as-judge reflection step |
| Tracing | LangFuse |
| UI | Streamlit: live audit feed, review queue, Q&A |

### Sample invoices

[`data/incoming/`](data/incoming) holds six made-up invoices to try it with: English, German and Spanish PDFs, a simulated scan, and one with missing fields. The pipeline writes its reports to `outputs/reports/`.

### Run it

```bash
git clone https://github.com/sharathsrini/Agentic-Invoice-Auditor.git
cd Agentic-Invoice-Auditor
uv sync                                     # Python 3.11+
cp env_sample .env                          # add your Azure OpenAI or Gemini key
uvicorn ai_invoice_auditor.main:app --reload            # API, ERP mock and pipeline
streamlit run ai_invoice_auditor/streamlit_app.py       # review UI
python scripts/process_all_invoices.py                  # run every sample invoice
```

### Tests

GitHub Actions runs everything that needs no key on every push and pull request: the benchmark and its scorer, the checker on all 300 cases, the page's rules in Node against the Python ones, the page itself in Chrome at two sizes, the numbers in this README, and the wiring of the pipeline. The latest summary is in [`results/summary.md`](results/summary.md). The tests that call a model run locally with your own key.

The full design, with data models, every agent's prompt and tools, guardrails and build order, is in [`docs/DESIGN.md`](docs/DESIGN.md).

Licence: [MIT](LICENSE).

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
