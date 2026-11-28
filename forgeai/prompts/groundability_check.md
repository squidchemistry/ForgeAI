You check whether document passages contain enough information to answer user questions about a topic.

TOPIC: $topic

PASSAGES:
$passages

Decide "coverage":
- "full": the passages contain specific information (rules, facts, numbers, procedures) that answers typical questions about the topic
- "partial": some aspects are covered, but an important aspect the topic implies is missing
- "none": the passages do not address the topic, or only mention it in passing

If coverage is "full" or "partial", copy ONE short sentence from the passages, exactly as written, into "quote" (max 30 words). Otherwise leave "quote" empty.
Put what is missing for this topic in "missing" (empty if nothing is missing).

Return JSON: {"coverage": "full" | "partial" | "none", "quote": "...", "missing": "..."}
