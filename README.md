<p align="center"><img src="assets/banner.svg" width="100%" alt="Agentic Invoice Auditor: Multilingual invoices read, checked against the ERP and explained"></p>

<p align="center"><a href="https://github.com/sharathsrini/Agentic-Invoice-Auditor/actions/workflows/run.yml"><img src="https://github.com/sharathsrini/Agentic-Invoice-Auditor/actions/workflows/run.yml/badge.svg" alt="Tests"></a></p>

Accounts teams get invoices as PDFs, Word files and phone scans, in several languages, and someone has to check each line against the purchase order. This project hands that job to a team of AI agents. They pick up new invoices, pull out the fields, translate German and Spanish into English, check every line against an ERP, flag what does not match, and write an audit report. Anything doubtful stops for a person to approve in a Streamlit app, and you can ask questions about every invoice processed so far.

<table>
<tr><td width="100%" align="center"><img src="ai_invoice_auditor_architecture_3x.png" width="100%" alt="System architecture"><br><sub>System architecture</sub></td></tr>
</table>

### The pipeline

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

[`data/incoming/`](data/incoming) holds test invoices that cover the awkward cases: English, German and Spanish PDFs, a scanned PNG, and a deliberately malformed file. Example reports are in [`outputs/reports/`](outputs/reports).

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

### Tests on every push

GitHub Actions installs the project from `uv.lock` and runs the 11 tests that need no API key on every push: the pipeline graph and its 7 nodes, the 10 MCP tools, the API routes, the audit report's sections and the RAG graph. The latest results are in [`results/summary.md`](results/summary.md). The tests that call a model (extraction, translation, reranking, answers and the RAG Triad check) run locally with your own key.

The full design, with data models, every agent's prompt and tools, guardrails and build order, is in [`docs/DESIGN.md`](docs/DESIGN.md).

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
