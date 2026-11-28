# ForgeAI: the agent that builds agents

ForgeAI takes a one-paragraph brief and a folder of documents and produces a tested agent: a system prompt, retrieval settings, a tool selection and an output contract. Along the way it writes its own evaluation set, judges the agent against it, fixes the failures it finds (at most 3 times) and reports honestly on what still fails.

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
| – | Human checkpoint (stretch) | done: `--review` |
| 3 | Agent generator | done: deterministic retrieval heuristics; tools pass 3 checks (corpus gate, verified quote, trigger term); prompt in named sections |
| 4 | Eval generator | done: answerable / multi-doc / ambiguous / out-of-scope / tool cases; every fact verified in its source; rejects logged; ~30% holdout |
| 5 | Judge | done: deterministic checks first; LLM verdicts must quote evidence; calibrated on gold vs corrupted answers |
| 6 | Critic–optimizer | done: deterministic failure classes → targeted JSON-patch from a fixed menu. A failure-aware LLM section rewrite is tried once a generic fix changes nothing, and is rejected if it quotes eval questions. A change is kept only if dev improves without net regressions; ≤3 iterations |
| 7 | Honest report | done: `report.md` leads with holdout score + 95% Wilson CI, lists every remaining failure with category and grader reason, judge calibration, rejected evals, assumptions, cost |
| 9 | Two demo runs | done: `runs/hr` (holdout 6/6, 85% overall) and `runs/procurement` (holdout 5/5, 83% → 88%), unattended on a T4 GPU. Results and a hand review are in [`demos/README.md`](demos/README.md) |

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

Known remaining weaknesses, found by reading every failure by hand (see [`demos/README.md`](demos/README.md)):
- The eval generator can still produce a multi-document question that glues two unrelated topics together. Verification proves that each fact is in its source, not that the question is well posed.
- The judge can miss a plausible-sounding inference the sources don't state ("unpaid leave policies are separate from disciplinary actions"). Invented numbers are always caught by the deterministic check; invented reasoning without numbers relies on the 8B judge.
