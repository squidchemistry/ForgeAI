# Document synthesis prompts

The demo documents are synthetic. A fictional company, Kestrel Ship Management, keeps them free of real data. Each file here is the exact prompt used to produce one document.

- **Model:** Claude Opus 5.5 (`claude-opus-5-5`) in Claude Code, default settings. The output was checked by hand for internal consistency (dates, amounts, cross-references) before it was committed.
- **Pipeline:** the prompt produces markdown in `demos/<demo>/source_md/`, and `python demos/render_pdfs.py` renders it to PDF in `demos/<demo>/docs/`. The factory only ever reads `docs/`. The procurement CSV is written straight into `docs/`.
- The documents come from a different, stronger model than the factory's own models, so the eval generator and judge (qwen2.5 / llama3.1) never grade their own text.

## Deliberate traps

| Demo | Trap | What should happen |
|---|---|---|
| hr | The brief asks for **health insurance cover**, but no document covers it | groundability flags it unsupported; the agent refuses; out-of-scope evals test it |
| hr | The travel policy says per-diem rates are in a separate schedule and gives **no rates** | the agent must not invent a per-diem figure |
| hr | Vendor hospitality on travel (travel policy) is capped by the gift limits (code of conduct); holiday travel (travel policy) earns a comp-off defined in the leave policy | multi-doc evals |
| procurement | The brief asks for **customs import duty**, but no document covers it | groundability flags it unsupported; the agent refuses |
| procurement | Supplier terms are keyed by `supplier_code` (HMS/BES) in the CSV, so "minimum order / warranty for part X" needs the CSV and a PDF | multi-doc evals, `csv_lookup` |
| procurement | Price × quantity, delivery-fee thresholds, percentage surcharges | `calculator`; judge number checks |
