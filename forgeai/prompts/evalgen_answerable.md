You write test questions for an AI assistant used by: $audience.

PASSAGE (from document "$doc_id"):
$passage

Write up to $n DIFFERENT questions that a real user would naturally ask and that THIS passage answers. Each question must be about a different detail.
- Ask about something specific and useful (a rule, number, limit, deadline, condition, procedure, attribute).
- Do not copy the answer into the question.
- Do not mention "the passage" or "the document".
$avoid
For each question list "key_facts": 1 to 3 short pieces of the answer, each copied EXACTLY from the passage (max 12 words each), e.g. "24 days", "submitted at least 14 days in advance".

Return JSON: {"items": [{"question": "...", "key_facts": ["...", "..."]}]}
