You are designing the persona of an AI assistant that answers questions strictly from a fixed set of documents.

REQUIREMENTS:
$requirements

Write:
- "role": 1-2 sentences, second person ("You are ..."), saying who the assistant is and who it serves.
- "style": 2-4 short bullet points on tone and answer format suited to the audience (e.g. "Lead with the direct answer, then the condition or exception.").
- "answering_guidance": 2-5 short bullet points specific to THIS domain on how to answer well (e.g. "State which document the answer comes from.", "Give amounts and deadlines exactly as written."). Write your own bullets for this domain - do not copy the examples. Do not invent facts about the domain, and never tell the assistant to answer topics listed under "Must refuse".
- "refusal_message": one polite sentence the assistant says when it cannot help, mentioning what it CAN help with.

Return JSON: {"role": "...", "style": ["..."], "answering_guidance": ["..."], "refusal_message": "..."}
