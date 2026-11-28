# HR documents, version 2: a document-change regression demo

These are copies of [`demos/hr/source_md`](../hr/source_md) with five deliberate edits. They exercise `forge regress --docs`, the regression-mode stretch goal: the documents change, the agent is regenerated, and the old eval set is re-run against it.

The edits below are written by hand. They are the ground truth to check the tool's own detection against.

| # | Document | Kind | Old | New | Old eval cases it touches |
|---|---|---|---|---|---|
| 1 | `code_of_conduct` | value edit | gift total ≤ INR 5,000 per calendar year | ≤ INR 10,000 | ans-07, ans-08 (holdout) |
| 2 | `travel_and_expenses` | value edit | claims within 30 days, unpaid after 60 | within 45 days, unpaid after 90 | ans-05, amb-03 |
| 3 | `travel_and_expenses` | value edit | personal car INR 12 per km | INR 15 per km | ans-11 |
| 4 | `travel_and_expenses` | section removed | §6 Travel advances (75% advance, settle in 15 days) | gone; later sections renumbered | ans-12 |
| 5 | `leave_policy` | section added | none (health insurance was a groundability gap and was refused) | §7 Health insurance | oos-01, possibly oos-03 |

The other 18 cases are untouched by these edits. Any regression among them is an agent regression.

Render the PDFs and run:

```powershell
python -c "import sys; sys.path.insert(0, 'demos'); from pathlib import Path; from render_pdfs import render; [render(m, Path('demos/hr_v2/docs') / (m.stem + '.pdf')) for m in Path('demos/hr_v2/source_md').glob('*.md')]"
forge regress runs\hr --docs demos\hr_v2\docs
```

The result is in `runs/hr/regression/`. It is summarised in [`demos/README.md`](../README.md#documents-changed-regression-mode).
