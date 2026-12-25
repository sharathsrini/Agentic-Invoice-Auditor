# Sample invoices

Six made-up invoices, for trying the pipeline by hand. Every company, price and account number is invented, and each page says so at the bottom.

```bash
python -m benchmark.samples   # makes every file in this folder again, the same each time
```

| File | What it is |
|---|---|
| `incoming/INV_EN_001.pdf` | English. One price is 15% above the order |
| `incoming/INV_EN_002.pdf` | English, correct |
| `incoming/INV_ES_003.pdf` | Spanish, correct |
| `incoming/INV_DE_004.pdf` | German, correct |
| `incoming/INV_EN_005_scan.png` | English, a simulated scan, correct |
| `incoming/INV_EN_006_malformed.pdf` | English. The invoice number and the currency are missing |

Next to each invoice is a `.meta.json` file that stands for the e-mail it came with.

`ERP_mockdata/` holds the buyer's records behind these six: vendors, purchase orders and goods. The mock ERP in `ai_invoice_auditor/api/erp_router.py` serves them.

These six are not a benchmark. For 300 invoices with known answers, see [`benchmark/`](../benchmark).
