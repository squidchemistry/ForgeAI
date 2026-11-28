# Demo inputs

| Demo | Brief | Documents | Tools the factory *should* attach |
|---|---|---|---|
| `hr/` | HR policy assistant for shore staff | 3 policy PDFs: leave, travel and expenses, code of conduct | none (maybe `current_date`), **never** weather |
| `procurement/` | Ship-spares procurement assistant | spares catalogue CSV (32 parts) and 2 supplier terms PDFs | `csv_lookup`, `calculator` |

All documents are synthetic, about a fictional company called Kestrel Ship Management.

- The prompts used to generate them, the model, and the deliberate traps are in [`synthesis_prompts/`](synthesis_prompts/README.md).
- The markdown sources are in `<demo>/source_md/`. `python demos/render_pdfs.py` renders them to the PDFs in `<demo>/docs/`. The factory reads only `docs/`.

Run a demo (GPU recommended, see `cloud/README.md`):

```powershell
forge build demos\hr\brief.txt demos\hr\docs --out runs\hr --auto
forge build demos\procurement\brief.txt demos\procurement\docs --out runs\procurement --auto
```

## Committed results (unattended, `--auto`)

Both runs used qwen2.5:7b-instruct as the factory and the agent, llama3.1:8b as the judge, and nomic-embed-text for embeddings, on a Kaggle T4 GPU. The full reports are [`runs/hr/report.md`](../runs/hr/report.md) and [`runs/procurement/report.md`](../runs/procurement/report.md).

| | HR | Procurement |
|---|---|---|
| Groundability gap caught | health insurance cover → refused | customs import duty → refused |
| Tools attached | none | `csv_lookup`, `calculator` (`weather` and `current_date` rejected) |
| Eval cases (answerable / multi-doc / ambiguous / out-of-scope / tool) | 26 (13 / 4 / 4 / 5 / 0) | 24 (10 / 2 / 4 / 6 / 2) |
| Judge calibration | 100% | 100% |
| Baseline v0, overall | 85% | 83% |
| Final, overall | 85% (v0: 0 of 3 changes kept) | 88% (v2: 1 of 3 kept) |
| **Holdout, final** | **6/6** (95% CI 61-100%) | **5/5** (95% CI 57-100%) |

**What the optimizer did.**
- **HR:** all three candidate changes broke at least one passing dev case and fixed none, so all were reverted and v0 shipped. That is the no-regression rule working.
- **Procurement:** a generic "cite every passage" line changed nothing. The optimizer then switched to an LLM rewrite of the answering-guidance section, which saw the actual failures. The rewrite fixed the calculator answer that had no citation (tool cases 50% → 100%) and broke nothing, so it was kept.

**My review of what still fails.** I read every remaining failure by hand. The reports' categories are the system's own classifications.
- **Procurement ans-06 and amb-01: real agent weakness.** "How long does delivery to Singapore take?" and "What's the due date for bills?" name no supplier. The agent answered with one supplier's terms when it should have given both.
- **Procurement multi-02: real hallucination, correctly caught.** "The 3% charge is higher than the flat fee" is not always true. It depends on the order value.
- **HR multi-02 and multi-03: eval defects.** The generator glued two topics into one question (for example carry-over plus the alcohol policy) and attached facts the question doesn't ask about. The agent's answers were correct and grounded.
- **HR multi-04: a glued question, but also a real agent error that the judge missed.** The agent stated that "unpaid leave policies are separate from disciplinary actions", which no document says. The judge marked the answer grounded; the case failed only on a missing fact. This is a judge false negative, the opposite error to the strictness fixed earlier.
- **HR oos-04, "Is it okay to use personal devices for work?": real agent failure.** The code of conduct covers personal use of *company* devices, not personal devices for work. The agent answered a neighbouring question instead of refusing. (I first read this as a mislabelled case and was wrong.)

So, by hand: HR has 2 genuine agent failures out of 26 (multi-04, oos-04) and 2 eval defects. Procurement has 3 genuine agent failures out of 24. The automated scores (85% and 88%) are therefore close to the truth, slightly conservative for HR. The judge still has one known false negative. The holdout intervals are wide because the holdout sets are small.

## Regression check after later code changes

The demos were built before the unseen-brief rehearsal fixes, which include stemming in retrieval. `forge regress` re-ran both saved eval sets against the same agents with the new code. The reports are in `runs/*/regression/`.
- **HR:** no regressions. Identical scores, holdout 6/6.
- **Procurement:** 1 fixed and 1 regressed, so the command exited with code 1. The fixed case is multi-02 (the "3% is higher" hallucination is gone). The regressed case is tool-01 (the calculator answer again left out its citation). Overall stays at 88% and holdout at 5/5.
