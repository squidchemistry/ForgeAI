# ForgeAI: the agent that builds agents

ForgeAI takes a one-paragraph brief and a folder of documents and produces a tested agent: a system prompt, retrieval settings, a tool selection and an output contract. Along the way it writes its own evaluation set, judges the agent against it, fixes the failures it finds (at most 3 times) and reports honestly on what still fails.

- **Demo video (6.5 min):** [`docs/Demo_Video.mp4`](docs/Demo_Video.mp4)
- **Live app (read-only):** https://forgeai-4h26.onrender.com. Chat works while the GPU model server is running; see [`HOSTING.md`](HOSTING.md).

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

ollama serve                      # separate terminal
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b
ollama pull nomic-embed-text
forge doctor                      # checks the server and models

forge inspect examples/smoke/docs
forge chat examples/smoke/agent.json -q "How many leave days can I carry over?"
forge build demos/hr/brief.txt demos/hr/docs --out runs/hr --auto
```

### Local web UI

```powershell
pip install -e ".[ui]"
forge ui                     # http://127.0.0.1:8000
```

A neo-brutalist single page served by FastAPI on 127.0.0.1 only. It lets you:
- **Browse runs:** every run in `runs/` with its holdout headline, version chart, scorecard, guard and tool decisions, the optimizer timeline (kept or reverted, with the exact patch), every eval case (the agent's answer, citations and grader notes), the report and regression reports.
- **Chat:** talk to any produced agent, with citations, tool calls, refusals and retrieved passages shown.
- **Build:** upload a brief and documents and watch the unattended build's log live. UI builds go to `runs/_scratch/ui/`.
- **Regression check:** one click from any run, or upload changed documents ("Documents changed…") to regenerate the agent and see what broke.

GPU jobs run one at a time.

Useful options:

```powershell
forge build <brief> <docs> --out runs/x --auto --max-minutes 30   # budget cap (also --max-tokens)
forge build <brief> <docs> --out runs/x --auto --patience 1       # stop after 1 iteration that didn't pay (default 2, 0 = off)
forge build <brief> <docs> --out runs/x --review                  # approve/edit requirements before generation
forge regress runs/hr --agent my_edited_agent.json                # re-run saved evals; exit 1 on regressions
forge regress runs/hr --docs demos/hr_v2/docs                      # documents changed: regenerate the agent, flag stale evals
forge rescore runs/hr                                             # re-apply the current refusal rule to saved answers
```

### Hosting it

The public demo is the same UI in read-only mode, in a Docker image that runs on Render or Hugging Face Spaces for free. Follow [`HOSTING.md`](HOSTING.md) step by step.

### No local GPU?

Run Ollama on a free Kaggle or Colab T4 and point `forge` at it. See [cloud/README.md](cloud/README.md):

```powershell
$env:FORGE_OLLAMA_URL = "https://<printed-url>.trycloudflare.com"
```

If no cloud is available, the CPU fallback profile uses 3B models: `$env:FORGE_CONFIG = "forgeai.cpu.yaml"`.

## Layout

```
forgeai/
  config.py        settings (forgeai.yaml + FORGE_* env overrides)
  schemas.py       every artifact as a pydantic model
  llm.py           Ollama chat and embeddings, JSON validate-and-retry, disk cache, usage accounting
  docs.py          PDF/DOCX/MD/TXT/CSV loading, corpus profile, chunking
  retrieval.py     hybrid BM25 + dense retrieval with absolute support signals
  tools.py         registry: csv_lookup, calculator, weather, current_date
  runtime.py       generic agent runtime, shared by chat and evals
  chat.py          CLI chat runner
  pipeline.py      end-to-end orchestration and run directory
  budget.py        token/time cap and the "stops paying for itself" rule for the optimizer (stretch)
  regress.py       `forge regress`: saved evals vs an edited or regenerated agent (stretch)
  rescore.py       `forge rescore`: re-judge saved answers after a judge rule change
  web/             `forge ui`: FastAPI backend + static neo-brutalist front end (stretch)
  stages/          intake, groundability, generator, evalgen, judge, optimizer, report
  prompts/*.md     every prompt the factory uses (committed)
demos/             two demo briefs, docs and synthesis prompts
runs/              committed artifacts of the demo runs
examples/smoke/    hand-written definition that exercises the runtime
```

## Status

| # | Requirement | State |
|---|---|---|
| 8 | Runnable chat runner | done: `forge chat` |
| – | Foundation (schemas, LLM, docs, retrieval, tools) | done and unit-tested |
| 1 | Intake interviewer | done: at most 5 questions; answers from the CLI, `--answers` YAML, or `--auto` (defaults logged as assumptions) |
| 2 | Groundability guard | done: absolute retrieval signals + LLM coverage verdict with a **verified verbatim quote**; gaps move to must_refuse |
| – | Stretch: human checkpoint | done: `--review` |
| – | Stretch: budget cap | done: `--max-tokens` / `--max-minutes` (or `budget:` in forgeai.yaml). Core stages always run so a report is always written; before each optimizer iteration the spend so far plus the measured cost of one eval pass is checked, and the report states why optimization stopped Independently of any cap, the optimizer **stops when iterations stop paying for themselves**: an iteration pays if its change is kept (dev improves without net regressions). After `patience` non-paying iterations in a row (default 2; `--patience`, or `budget.patience` / `budget.min_gain` in forgeai.yaml), it stops before the next full eval pass. The report gives the reason and each iteration's cost in tokens and minutes |
| – | Stretch: regression mode | done: `forge regress <run> [--agent edited.json \| --docs new_docs/]` re-runs the saved eval set (same eval date) and diffs every case against `results/final.json`. With `--docs` the agent is **regenerated** from the changed documents (guard + generator on the pre-guard requirements, kept optimizer patches replayed); every expected fact is re-checked against the new text, so each regression is labelled *document changed* or *agent*, and the agent's answer to a changed fact is checked for the new vs the old value. Writes `regression/<time>.md`; exits 1 on agent regressions or stale facts the agent still states (CI gate). Demo: [`demos/hr_v2`](demos/hr_v2/CHANGES.md) |
| – | Stretch: UI and hosting | done: `forge ui`. Browse runs, chat with agents, and start builds and regression checks from the browser (see above). Hosting: `Dockerfile` plus a Render blueprint and a Hugging Face Space card. The hosted app runs `--read-only`: no builds or regression jobs, rate-limited chat, and the model server's address is never shown. Step-by-step guide: [`HOSTING.md`](HOSTING.md) |
| – | Stretch: tournament, naive-RAG baseline | not built |
| 3 | Agent generator | done: deterministic retrieval heuristics; tools pass 3 checks (corpus gate, verified quote, trigger term); prompt in named sections |
| 4 | Eval generator | done: answerable / multi-doc / ambiguous / out-of-scope / tool cases; every fact verified in its source; rejects logged; ~30% holdout |
| 5 | Judge | done: deterministic checks first; LLM verdicts must quote evidence; calibrated on gold vs corrupted answers |
| 6 | Critic–optimizer | done: deterministic failure classes → targeted JSON-patch from a fixed menu. A failure-aware LLM section rewrite is tried once a generic fix changes nothing, and is rejected if it quotes eval questions. A change is kept only if dev improves without net regressions; ≤3 iterations |
| 7 | Honest report | done: `report.md` leads with holdout score + 95% Wilson CI, lists every remaining failure with category and grader reason, judge calibration, rejected evals, assumptions, cost |
| 9 | Two demo runs | done: `runs/hr` (holdout 5/6, 81% overall, re-scored with the strict refusal rule) and `runs/procurement` (holdout 5/5, 83% → 88%), unattended on a T4 GPU. Results and a hand review are in [`demos/README.md`](demos/README.md) |

## Design decisions (trust measures)

- **Deterministic first.** Failure classification, citation checks, refusal checks and fact matching are code. The LLM is used only where meaning has to be judged.
- **Constrained JSON.** Every LLM output is decoded against its pydantic schema and validated. If validation fails, the model is shown the error and retries.
- **Contract enforced at runtime.** Citations to documents the agent never retrieved are dropped and logged as violations.
- **Two-key tool selection.** A tool is attached only if it passes a hard check on the corpus and the LLM quotes a line from the brief that needs it.
- **Held-out eval split.** The optimizer sees only the dev split, and the report leads with the held-out score.
- **A different judge family.** The judge model differs from the agent model to counter self-preference. The judge's own accuracy is measured on deliberately corrupted answers.
- **Graceful degradation.** An unattended run should finish with an honest report rather than crash.

## What the first real-model runs exposed (and the fixes)

Unit tests used scripted fake models. The first GPU runs with qwen2.5:7b (agent and factory) and llama3.1:8b (judge) found these problems. Each is now fixed and covered by a test.

| Symptom | Cause | Fix |
|---|---|---|
| Baseline 17%: correct answers failed | Agent cited `"[leave_policy.md]"`, copying the context's bracket labels, so exact-match citation checks dropped them all | `runtime.resolve_citation`: strip brackets and quotes, ignore case and folders, accept passage numbers. Anything not retrieved is still rejected |
| Judge failed 1/3 of *correct* calibration answers | The 8B judge invented claims the answer never made ("Compliance is a department") and failed them | An "unsupported" claim counts only if its words are in the answer, are not verbatim in the sources, and a focused one-claim recheck cannot produce a supporting quote that is verified to exist in the sources |
| Correct paraphrases failed | The judge quoted the fact instead of the answer as its evidence | A judge "yes" stands if the answer carries at least 60% of the fact's words and all of its numbers |
| A key fact "0 days" counted as present | It was found inside "within 60 days" | Verbatim matching requires whole words |
| No multi-document cases | The model filed facts under the wrong passage, or returned whole sentences as facts | Facts are verified against both passages. Long sentences are cut to numbered clauses, or to their first 12 words |
| Cases required facts the question never asked about | The model listed every fact in the passage | Unrelated facts are dropped, but only when a related one remains, so a bare answer like "24 months" survives |
| "Out-of-scope" cases the documents partly answer | The 7B model calls nearly everything "partial" | Must-refuse-topic questions are accepted by the brief's own rules. Others need low similarity to the documents (below 0.64) |
| The optimizer repeated generic fixes that changed nothing | The failure-aware LLM rewrite came last on the menu | After a fix that fixes nothing, that category's next try is the LLM rewrite, which sees the real failures |

A rehearsal on an unseen brief (an IT helpdesk; `.docx` + `.txt` + `.csv` documents written for the test, not committed) found five more problems:

| Symptom | Cause | Fix |
|---|---|---|
| `csv_lookup` rejected although the brief said "...what a licence costs... so it should look those up" | The tool check read only the quoted fragment, and only matched whole column names like `licence_cost_inr_per_year` | The quote is judged together with the sentence before it, and distinctive column words ("licence", "install") count |
| "Laptop repair" passed the guard | Laptops are mentioned in the documents and repairs never are. The model said "partial" and retrieval was weak, but neither signal alone tripped the guard | "Partial" plus weak retrieval now means not covered |
| "Never reveal anyone's password" became refuse topic "passwords", clashing with answer topic "password policy" | Intake turned a banned action into a banned topic | A refuse entry inside an answer topic is narrowed to the banned action, and the change is logged as an assumption |
| "Installation times" flagged as missing from a catalogue with an `install_lead_time_days` column | Exact word matching | Light stemming, applied the same way to queries and documents |
| "Can you help me reset my password?" generated as an out-of-scope case | The similarity cut-off tuned on HR did not transfer | A candidate is rejected when the coverage check's verified quote shares the question's key words |

The documents-changed regression demo (`demos/hr_v2`) exposed one more:

| Symptom | Cause | Fix |
|---|---|---|
| Generic advice that ends with a redirect passed as a refusal (HR holdout oos-05). An invented travel-advance procedure that ends with the scope disclaimer was graded "refused an answerable question" instead of a hallucination (HR v2 ans-12) | The judge treated the agent's own `refused` flag, or any refusal phrase, as a refusal | `textmatch.is_refusal`: an answer is a refusal only if, after removing refusal sentences (apologies, scope statements, "does not exist", "please check / ask HR"), at most 12 words remain. `forge rescore` re-applied this to the saved demo answers. Only HR oos-05 changed, so the HR holdout is now 5/6. No optimizer decision flipped. Procurement's refusals, including "that part number does not exist, please check it", are unchanged |

A later re-build of the HR demo with the current code exposed a hole in the guard itself:

| Symptom | Cause | Fix |
|---|---|---|
| "Health insurance cover" (named in the brief, absent from the documents) was never flagged | Intake listed 18 topics taken from the documents' section headings, not from the brief, and the 12-topic cap cut the rest. The guard only checks topics intake lists, so a gap the documents can't show was invisible | `intake.brief_topics` reads the topics the brief itself enumerates, deterministically. Any that the requirements don't cover are added back as must-answer topics, logged as assumptions, and ordered first so the cap cannot drop them. Limitation: only comma lists are read, so a topic named in a plain sentence (procurement's "customs import duty") still depends on the model |

Re-build with the fix (a scratch run, not committed; the committed demo is the original build): the guard flagged health insurance cover again, holdout 6/6, overall 85% → 89%. Iteration 1 was kept and iteration 2 reverted, and each iteration's cost is in the report (≈51k tokens / 2.4 min and ≈54k tokens / 8.7 min). The "stops paying for itself" rule did not fire: iteration 1 paid, and the optimizer then ran out of patches to try. That rule is so far covered by unit tests only.

Final rehearsal, fully unattended: holdout 5/9 (56%), overall 54% → 58%. The guard caught laptop repair and `csv_lookup` was attached. The kept optimizer change was a "no background knowledge" grounding rule.

Known remaining weaknesses, found by reading every failure by hand (see [`demos/README.md`](demos/README.md)):
- The eval generator can still produce a multi-document question that glues two unrelated topics together. Verification proves that each fact is in its source, not that the question is well posed.
- The judge can miss a plausible-sounding inference the sources don't state ("unpaid leave policies are separate from disciplinary actions"). Invented numbers are always caught by the deterministic check; invented reasoning without numbers relies on the 8B judge.
- The 7B agent over-answers questions next to its domain ("is there a way to get a new laptop if mine is broken?") instead of refusing. In the rehearsal, neither prompt edits nor the LLM rewrite fixed it. A retrieval-score floor was considered and rejected on the data: the top retrieval scores of out-of-scope and answerable questions overlap (rehearsal 0.68-0.75 vs 0.67-0.87; procurement fully overlapping). A stronger agent model is the real fix.
- Judge calibration tests answerable cases only (gold, padded, dropped fact, swapped number, injected claim). The refusal judgement has no calibration variants. It is covered by unit tests built from real answers instead (see below).
