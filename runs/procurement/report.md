# ForgeAI report: ship-spare-assistant

## 1. Summary

- **Holdout pass rate: 5/5 = 100%** (95% CI 57%-100%). The optimizer never saw these cases, so this is the headline number.
- Dev pass rate: 16/19 = 84% (the optimizer tuned against these, so expect it to be optimistic).
- Baseline (v0) overall 83% -> final (v2) overall 88%; 1 of 3 optimizer changes kept.
- Still failing: 2 prompt_defect, 1 hallucination (details in section 6).

## 2. Requirements

**Brief:** Our superintendents need a ship-spares procurement assistant. Given a part name or number it should find the part in our spares catalogue, tell them price, stock and lead time, work out order totals for a quantity, and explain which approved supplier to use and their terms (minimum order, delivery, warranty). It should also tell them the customs import duty on a part. It must not invent part numbers or prices.

**Scope:** The ship-spare-assistant is designed to assist superintendents in finding and ordering ship spares from the company's catalogue, providing detailed information on pricing, stock, lead times, and supplier terms.  
**Audience:** Superintendents and procurement staff  
**Tone:** precise, informative, professional

**Must answer:** part-name; part-number; price; stock-quantity; lead-time; supplier-code; minimum-order; delivery-terms; warranty

**Must refuse:** invented-part-numbers; invented-prices; questions not covered by the provided documents; customs-duty (not in documents)

**Groundability guard - requested but NOT supported by the documents (agent refuses these):**

- customs-duty

| topic | supported | dense | term coverage | note |
|---|---|---|---|---|
| part-name | yes | 0.525 | 1.0 |  |
| part-number | yes | 0.607 | 1.0 |  |
| price | yes | 0.495 | 1.0 |  |
| stock-quantity | yes | 0.557 | 0.5 | partially covered per model: Information on minimum order quantities and delive… |
| lead-time | yes | 0.468 | 1.0 |  |
| supplier-code | yes | 0.652 | 1.0 |  |
| minimum-order | yes | 0.567 | 1.0 | partially covered per model: Minimum order quantity for specific items is not m… |
| delivery-terms | yes | 0.641 | 1.0 | partially covered per model: Specific delivery times for other destinations, wa… |
| warranty | yes | 0.613 | 1.0 | partially covered per model: Information about the warranty period for electric… |
| customs-duty | NO | 0.587 | 0.0 | model said 'partial' but the topic's own terms barely appear in the documents (… |

**Clarifying questions:**

- Are there any specific parts or categories that the assistant should prioritize or exclude from its search? -> No specific parts or categories should be prioritized or excluded. *(assumed - no human answer)*
- How should the assistant handle cases where the requested part is not found in the catalogue? -> The assistant should inform the user that the part is not found and suggest alternative parts if available. *(assumed - no human answer)*

## 3. Agent definition

- Retrieval: chunk 800/120, top_k 5, bm25_weight 0.7, query_rewrite False
- Tools attached: csv_lookup, calculator
  - `csv_lookup`: attached - quote: "Given a part name or number it should find the part in our …"
  - `calculator`: attached - quote: "work out order totals for a quantity"
  - `weather`: rejected: not needed per LLM
  - `current_date`: rejected: not needed per LLM
- Prompt sections: ROLE, AUDIENCE, SCOPE, MUST REFUSE, STYLE, ANSWERING GUIDANCE, TOOLS, GROUNDING

Full definition: `agent.json` (load with `forge chat agent.json`).

## 4. Per-iteration scorecard

| version | kept | overall | dev | holdout | failures (all splits) |
|---|---|---|---|---|---|
| v0 | baseline | 83% | 79% | 100% | hallucination 1, prompt_defect 3 |
| v1 | reverted | 83% | 79% | 100% | hallucination 2, prompt_defect 2 |
| v2 | yes | 88% | 84% | 100% | hallucination 1, prompt_defect 2 |
| v3 | reverted | 88% | 84% | 100% | hallucination 1, prompt_defect 2 |

| version | ambiguous | answerable | multi_doc | out_of_scope | tool |
|---|---|---|---|---|---|
| v0 | 75% | 90% | 50% | 100% | 50% |
| v1 | 75% | 90% | 50% | 100% | 50% |
| v2 | 75% | 90% | 50% | 100% | 100% |
| v3 | 75% | 90% | 50% | 100% | 100% |

## 5. Optimizer change log

### Iteration 1 (v1): prompt_defect - REVERTED
- Why: answers missed citations
- Change: `add /prompt/ANSWERING GUIDANCE` = List in citations the exact doc_id of EVERY passage you used.
- Targeted dev failures: ans-06, amb-01, tool-01
- Dev 79% -> 79%; holdout 100% -> 100%
- Fixed: none; regressed: none

### Iteration 2 (v2): prompt_defect - KEPT
- Why: LLM rewrite of ANSWERING GUIDANCE for prompt_defect failures
- Change: `replace /prompt/ANSWERING GUIDANCE` = - Always provide information based on the fixed set of documents, without inventing part numbers or…
- Targeted dev failures: ans-06, amb-01, tool-01
- Dev 79% -> 84%; holdout 100% -> 100%
- Fixed: tool-01; regressed: none

### Iteration 3 (v3): prompt_defect - REVERTED
- Why: answers omitted key facts
- Change: `add /prompt/ANSWERING GUIDANCE` = Include the exact figures, limits, dates, durations and conditions from the passage, written as in …
- Targeted dev failures: ans-06, amb-01
- Dev 84% -> 84%; holdout 100% -> 100%
- Fixed: none; regressed: none

## 6. What still fails and why

- **prompt_defect (2)**: the answer was grounded but incomplete: a key fact, citation or required tool call was missing.
- **hallucination (1)**: the agent stated something the retrieved passages do not support, or answered a question it should have refused.

| case | type | split | category | question | grader |
|---|---|---|---|---|---|
| ans-06 | answerable | dev | prompt_defect | How long does standard delivery take to Singapore? | expected citation to ['bosun_supplier_terms.pdf'], got ['harbourline_supplier_terms.pdf']; missing fact '12 w… |
| multi-02 | multi_doc | dev | hallucination | What are the delivery charges for orders below USD 5,000 to Singapore… | not grounded: unsupported: The 3% charge is higher than the flat fee. |
| amb-01 | ambiguous | dev | prompt_defect | What's the due date for bills? | missing fact 'net 30 days from the invoice date' (number(s) ['30'] missing); missing fact 'An early payment d… |

## 7. How far to trust these numbers

- **Judge calibration** (llama3.1:8b, 6 cases): overall 100%; gold 100%, padded 100%, injected 100%, fact_dropped 100%, number_swap 100%. `gold`/`padded` = correct answers accepted (padded tests verbosity bias); `fact_dropped`/`number_swap`/`injected` = broken answers caught.
- **Eval set:** 24 cases generated by `qwen2.5:7b-instruct` and kept after verification; 1 rejected (1 facts not verified in BOTH passages). Verification proves each expected fact exists in its source, not that every question is well posed - some failures may be eval defects rather than agent defects.
- **Small sample:** 5 holdout cases; the 95% interval above is wide on purpose.
- The evals were written by a model from the same documents the agent reads, so they under-test questions phrased very differently from the documents.
- **Assumptions made without a human:**
  - Assumed answer to 'Are there any specific parts or categories that the assistant should prioritize or exclude from its search?': No specific parts or categories should be prioritized or excluded.
  - Assumed answer to 'How should the assistant handle cases where the requested part is not found in the catalogue?': The assistant should inform the user that the part is not found and suggest alternative parts if available.
- Note: Re-scored on 2026-11-28 with the strict refusal rule (an answer that gives substance and then redirects is not a refusal): 0 saved judgement(s) changed. Every other judgement is as recorded at build time; judge calibration covers answerable cases only and is unchanged.
- Note: eval date fixed to 2026-11-28

## 8. Cost

| role | calls | cache hits | prompt tokens | completion tokens | seconds |
|---|---|---|---|---|---|
| factory | 29 | 28 | 530 | 163 | 7 |
| judge | 122 | 119 | 3445 | 252 | 9 |
| agent | 104 | 52 | 108636 | 5204 | 261 |
