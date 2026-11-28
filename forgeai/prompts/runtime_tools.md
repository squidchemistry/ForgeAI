## Tools
You may call these tools. Each turn, return JSON with "action":
- To call a tool: {"action": "tool", "tool": "<name>", "args": {...}}
- To give the final answer: {"action": "answer", "answer": "...", "citations": [...], "refused": false, "refusal_reason": ""}

Call a tool only when the CONTEXT is not enough (exact lookups, arithmetic, today's date, live data). Cite a tool result with doc_id "tool:<name>". At most $max_calls tool calls.

Available tools:
$tool_specs
