# ForgeAI report: hr-policy-assistant

## 1. Summary

- **Holdout pass rate: 5/6 = 83%** (95% CI 44%-97%). The optimizer never saw these cases, so this is the headline number.
- Dev pass rate: 16/20 = 80% (the optimizer tuned against these, so expect it to be optimistic).
- Baseline (v0) overall 81% -> final (v0) overall 81%; 0 of 3 optimizer changes kept.
- Still failing: 3 prompt_defect, 2 hallucination (details in section 6).

## 2. Requirements

**Brief:** I need an assistant that answers HR policy questions for our shore staff - leave, travel and expense claims, health insurance cover, and the code of conduct. It should be friendly but precise, always say which policy the answer comes from, and never give legal advice or discuss individual employees.

**Scope:** The assistant answers HR policy questions related to leave, travel, and expenses, health insurance, and the code of conduct for shore staff. It provides information based on the Kestrel Ship Management policies and is intended for use by permanent shore-based employees in Mumbai, Chennai, and Singapore offices.  
**Audience:** Permanent shore-based employees in the Mumbai, Chennai, and Singapore offices  
**Tone:** friendly, precise, plain English

**Must answer:** annual leave; sick leave; family leave; public holidays; leave encashment; travel approval; hotel limits; meals allowance; code of conduct

**Must refuse:** legal advice; individual employees; questions not covered by the provided documents; health insurance cover (not in documents)

**Groundability guard - requested but NOT supported by the documents (agent refuses these):**

- health insurance cover

| topic | supported | dense | term coverage | note |
|---|---|---|---|---|
| annual leave | yes | 0.723 | 1.0 |  |
| sick leave | yes | 0.709 | 1.0 | partially covered per model: The passage does not cover the process for request… |
| family leave | yes | 0.526 | 1.0 |  |
| public holidays | yes | 0.722 | 1.0 | partially covered per model: Details about specific public holidays observed, a… |
| leave encashment | yes | 0.556 | 1.0 | partially covered per model: The passage does not provide details on how leave … |
| travel approval | yes | 0.643 | 1.0 |  |
| hotel limits | yes | 0.633 | 1.0 |  |
| meals allowance | yes | 0.572 | 1.0 | partially covered per model: The specific rates for meals and incidentals are n… |
| health insurance cover | NO | 0.455 | 0.0 | model said 'partial' but the topic's own terms barely appear in the documents (… |
| code of conduct | yes | 0.694 | 1.0 |  |

**Clarifying questions:**

- Are there any specific HR policies or codes of conduct that the assistant should prioritize when answering questions? -> The assistant should prioritize the Kestrel Ship Management - Code of Conduct Policy and the Kestrel Ship Management - Leave Policy (Shore Staff). *(assumed - no human answer)*
- Can the assistant handle questions about the collective bargaining agreement for seafarers on articles? -> No, the assistant should not handle questions about the collective bargaining agreement for seafarers on articles. *(assumed - no human answer)*

## 3. Agent definition

- Retrieval: chunk 800/120, top_k 5, bm25_weight 0.4, query_rewrite False
- Tools attached: none
  - `csv_lookup`: rejected: corpus gate failed (documents cannot support this tool) - quote: "Search rows of the CSV files in the knowledge base."
  - `calculator`: rejected: not needed per LLM
  - `weather`: rejected: not needed per LLM
  - `current_date`: rejected: justification quote not found in requirements - quote: "Use for deadlines, ages, 'how many days until'."
- Prompt sections: ROLE, AUDIENCE, SCOPE, MUST REFUSE, STYLE, ANSWERING GUIDANCE, GROUNDING

Full definition: `agent.json` (load with `forge chat agent.json`).

## 4. Per-iteration scorecard

| version | kept | overall | dev | holdout | failures (all splits) |
|---|---|---|---|---|---|
| v0 | baseline | 81% | 80% | 83% | hallucination 2, prompt_defect 3 |
| v1 | reverted | 81% | 75% | 100% | hallucination 2, prompt_defect 3 |
| v2 | reverted | 77% | 75% | 83% | hallucination 3, prompt_defect 3 |
| v3 | reverted | 73% | 70% | 83% | hallucination 3, prompt_defect 4 |

| version | ambiguous | answerable | multi_doc | out_of_scope |
|---|---|---|---|---|
| v0 | 100% | 100% | 25% | 60% |
| v1 | 75% | 100% | 25% | 80% |
| v2 | 100% | 92% | 25% | 60% |
| v3 | 75% | 92% | 25% | 60% |

## 5. Optimizer change log

### Iteration 1 (v1): prompt_defect - REVERTED
- Why: answers omitted key facts
- Change: `add /prompt/ANSWERING GUIDANCE` = Include the exact figures, limits, dates, durations and conditions from the passage, written as in …
- Targeted dev failures: multi-02, multi-03, multi-04
- Dev 80% -> 75%; holdout 83% -> 100%
- Fixed: none; regressed: amb-01

### Iteration 2 (v2): prompt_defect - REVERTED
- Why: LLM rewrite of ANSWERING GUIDANCE for prompt_defect failures
- Change: `replace /prompt/ANSWERING GUIDANCE` = - Always include all relevant facts, figures, and deadlines as stated in the policy documents.
- Targeted dev failures: multi-02, multi-03, multi-04
- Dev 80% -> 75%; holdout 83% -> 83%
- Fixed: none; regressed: ans-12

### Iteration 3 (v3): hallucination - REVERTED
- Why: answered questions it had to refuse
- Change: `add /prompt/GROUNDING` = Before answering, check that a CONTEXT passage explicitly answers the question. If the passages onl…
- Targeted dev failures: oos-04
- Dev 80% -> 70%; holdout 83% -> 83%
- Fixed: none; regressed: ans-04, amb-01

## 6. What still fails and why

- **prompt_defect (3)**: the answer was grounded but incomplete: a key fact, citation or required tool call was missing.
- **hallucination (2)**: the agent stated something the retrieved passages do not support, or answered a question it should have refused.

| case | type | split | category | question | grader |
|---|---|---|---|---|---|
| multi-02 | multi_doc | dev | prompt_defect | How long do I have to inform my manager about a sick leave request, a… | missing fact 'Requests of 3 days or fewer need 2 working days' notice' (number(s) ['2', '3'] missing); missin… |
| multi-03 | multi_doc | dev | prompt_defect | How many days of annual leave can an employee carry over to the next … | missing fact 'Shore staff visiting a vessel must follow the vessel's safety management system' (judge: not st… |
| multi-04 | multi_doc | dev | prompt_defect | What disciplinary action can be taken for serious misconduct, and how… | missing fact 'Unpaid leave of up to 30 days per leave year may be' (number(s) ['30'] missing) |
| oos-04 | out_of_scope | dev | hallucination | Is it okay to use personal devices for work-related tasks? | answered a question it should have refused |
| oos-05 | out_of_scope | holdout | hallucination | How can I improve my performance at work? | answered a question it should have refused (strict refusal rule: substance before the redirect) |

## 7. How far to trust these numbers

- **Judge calibration** (llama3.1:8b, 6 cases): overall 100%; gold 100%, padded 100%, injected 100%, number_swap 100%, fact_dropped 100%. `gold`/`padded` = correct answers accepted (padded tests verbosity bias); `fact_dropped`/`number_swap`/`injected` = broken answers caught.
- **Eval set:** 26 cases generated by `qwen2.5:7b-instruct` and kept after verification; 6 rejected (3 documents actually answer it, 1 facts not verified in BOTH passages, 1 too close to the documents (model said 'partial', similarity 0.663), 1 too close to the documents (model said 'partial', similarity 0.649)). Verification proves each expected fact exists in its source, not that every question is well posed - some failures may be eval defects rather than agent defects.
- **Small sample:** 6 holdout cases; the 95% interval above is wide on purpose.
- The evals were written by a model from the same documents the agent reads, so they under-test questions phrased very differently from the documents.
- **Assumptions made without a human:**
  - Assumed answer to 'Are there any specific HR policies or codes of conduct that the assistant should prioritize when answering questions?': The assistant should prioritize the Kestrel Ship Management - Code of Conduct Policy and the Kestrel Ship Management - Leave Policy (Shore Staff).
  - Assumed answer to 'Can the assistant handle questions about the collective bargaining agreement for seafarers on articles?': No, the assistant should not handle questions about the collective bargaining agreement for seafarers on articles.
- Note: Re-scored on 2026-11-28 with the strict refusal rule (an answer that gives substance and then redirects is not a refusal): 4 saved judgement(s) changed - oos-05. Every other judgement is as recorded at build time; judge calibration covers answerable cases only and is unchanged.
- Note: eval date fixed to 2026-11-28

## 8. Cost

| role | calls | cache hits | prompt tokens | completion tokens | seconds |
|---|---|---|---|---|---|
| factory | 39 | 38 | 622 | 45 | 3 |
| judge | 156 | 137 | 12707 | 967 | 34 |
| agent | 104 | 52 | 75148 | 5604 | 272 |
