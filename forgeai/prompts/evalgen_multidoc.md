You write test questions for an AI assistant used by: $audience.

PASSAGE A (from "$doc_a"):
$passage_a

PASSAGE B (from "$doc_b"):
$passage_b

Write ONE natural question whose complete answer needs information from BOTH passages (for example: a rule from A that applies to an item in B, or two related limits a user would compare).
The question must make sense to a real user. If the passages have no natural connection, return "question": "" - do NOT glue two unrelated questions together with "and".

List "facts_a": 1-2 short facts copied EXACTLY from passage A that the answer needs (max 12 words each).
List "facts_b": 1-2 short facts copied EXACTLY from passage B that the answer needs (max 12 words each).

Return JSON: {"question": "...", "facts_a": ["..."], "facts_b": ["..."]}
