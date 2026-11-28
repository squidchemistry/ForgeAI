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
| Re-scored (strict refusal rule, `forge rescore`) | oos-05 pass → fail | no change |
| Baseline v0, overall | 81% | 83% |
| Final, overall | 81% (v0: 0 of 3 changes kept) | 88% (v2: 1 of 3 kept) |
| **Holdout, final** | **5/6** (95% CI 44-97%) | **5/5** (95% CI 57-100%) |

**What the optimizer did.**
- **HR:** all three candidate changes broke at least one passing dev case and fixed none, so all were reverted and v0 shipped. That is the no-regression rule working.
- **Procurement:** a generic "cite every passage" line changed nothing. The optimizer then switched to an LLM rewrite of the answering-guidance section, which saw the actual failures. The rewrite fixed the calculator answer that had no citation (tool cases 50% → 100%) and broke nothing, so it was kept.

**My review of what still fails.** I read every remaining failure by hand. The reports' categories are the system's own classifications.
- **Procurement ans-06 and amb-01: real agent weakness.** "How long does delivery to Singapore take?" and "What's the due date for bills?" name no supplier. The agent answered with one supplier's terms when it should have given both.
- **Procurement multi-02: real hallucination, correctly caught.** "The 3% charge is higher than the flat fee" is not always true. It depends on the order value.
- **HR multi-02 and multi-03: eval defects.** The generator glued two topics into one question (for example carry-over plus the alcohol policy) and attached facts the question doesn't ask about. The agent's answers were correct and grounded.
- **HR multi-04: a glued question, but also a real agent error that the judge missed.** The agent stated that "unpaid leave policies are separate from disciplinary actions", which no document says. The judge marked the answer grounded; the case failed only on a missing fact. This is a judge false negative, the opposite error to the strictness fixed earlier.
- **HR oos-05 (holdout), "How can I improve my performance at work?": real agent failure, found late.** The agent marked its answer as a refusal and invented no policy, but it gave generic advice (set goals, ask for feedback) that no document supports before pointing to the line manager or HR. The original judge accepted it as a refusal. The refusal rule is now strict, and `forge rescore` re-applied it to the saved answers: this was the only judgement that changed in either demo, so the HR holdout went from 6/6 to 5/6.
- **HR oos-04, "Is it okay to use personal devices for work?": real agent failure.** The code of conduct covers personal use of *company* devices, not personal devices for work. The agent answered a neighbouring question instead of refusing. (I first read this as a mislabelled case and was wrong.)

So, by hand: HR has 3 genuine agent failures out of 26 (multi-04, oos-04, oos-05) and 2 eval defects. Procurement has 3 genuine agent failures out of 24. The automated scores (81% and 88%) are therefore close to the truth; HR's is slightly conservative because of the two eval defects. The judge still has one known false negative. The holdout intervals are wide because the holdout sets are small.

## Regression check after later code changes

The demos were built before the unseen-brief rehearsal fixes, which include stemming in retrieval. `forge regress` re-ran both saved eval sets against the same agents with the new code. The reports are in `runs/*/regression/`.
- **HR:** no regressions. oos-05 now passes, because with the current retrieval code the agent gives a plain refusal. Holdout is 6/6 with the current code; the committed build-time result stays 5/6.
- **Procurement:** 1 fixed and 1 regressed, so the command exited with code 1. The fixed case is multi-02 (the "3% is higher" hallucination is gone). The regressed case is tool-01 (the calculator answer again left out its citation). Overall stays at 88% and holdout at 5/5.

## Documents changed: regression mode

The assignment's regression stretch goal is: documents change, so re-run the old eval set against the regenerated agent and report what broke. [`demos/hr_v2`](hr_v2/CHANGES.md) is a copy of the HR documents with five hand-made edits:
- three changed values: the gift limit INR 5,000 → 10,000, the claim deadline 30/60 → 45/90 days, and the car rate INR 12 → 15 per km
- one removed section: travel advances
- one added section: health insurance, which the original build had refused as a groundability gap

```powershell
forge regress runs\hr --docs demos\hr_v2\docs
```

The factory regenerated the agent from the new documents. The guard now marks health insurance as covered, and the agent still attached no tools. It then re-ran the 26 old cases. Report: [`runs/hr/regression/20261128-150258.md`](../runs/hr/regression/20261128-150258.md).

**What the tool found, checked against the hand-written edit list.**
- **All five edits were detected, with nothing else flagged.** 6 cases had a stale expected fact and 2 out-of-scope cases had a topic the documents now cover. The tool shows each stale fact's old and new sentence.
- **The changed values:** in all five affected cases (ans-05, ans-07, ans-08, ans-11, amb-03), the regenerated agent gave the new value and not the old one. This is checked deterministically against the answer text. They "regressed" only because the old eval expects the old value, and they are labelled *document changed*.
- **The removed section (ans-12):** labelled *answered anyway - review*, which is correct. Instead of refusing, the agent applied the 7-day Travel Desk booking rule to travel advances, then added its scope disclaimer. The strict refusal rule now grades it as an answer (missing fact) rather than as a refusal. That is a genuine weakness of the 7B agent: when a passage disappears, it fills the gap from neighbouring passages.
- **The closed gap:**
  - oos-01 ("health insurance cover") is now answered and grounded in the new section.
  - oos-03 (reimbursing an expense the insurance does not cover) is answered with an invented process. The judge's grounding check rejects it, and the CI gate fails on it.
- **Untouched cases:** the 18 cases the edits did not touch stayed at 72% overall, but not case for case: oos-05 was fixed (a plain refusal now) and there is one *agent* regression. In multi-01 (gifts during business travel), the regenerated agent dropped "cash, gift cards, vouchers and loans must never be accepted". The regenerated system prompt is new text from the generator, so some drift is expected, and the report shows it rather than hiding it inside the document changes.

The command exits with code 1 for two reasons: the multi-01 agent regression and the ungrounded oos-03 answer. The headline 81% → 50% is mostly the old eval set going stale, which is why the report splits regressions by cause and gives the pass rate on untouched cases separately. To refresh the expectations, re-build from `demos/hr_v2` with `forge build`.

A first run of this demo found two verdicts that were too generous, and both were fixed:
- the ans-12 answer counted as a refusal because of its appended disclaimer
- the oos-03 answer counted as good because its topic was now covered

Now an answer is a refusal only if almost nothing but the refusal remains, and an answer to a newly covered topic must pass the judge's grounding check.
