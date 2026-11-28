You are choosing tools for an AI assistant. Attach a tool ONLY if the requirements below clearly need what it does. Extra tools are a defect: an HR policy assistant must not get a weather tool. When unsure, the answer is "needed": false.

REQUIREMENTS:
$requirements

AVAILABLE TOOLS:
$tools

For EVERY tool above, return a decision:
- "needed": true only if users of this assistant will ask for something the tool does
- "quote": if needed, copy the exact words from the REQUIREMENTS that show the need (verbatim, max 20 words); otherwise ""
- "reason": one sentence

Return JSON: {"decisions": [{"tool": "<name>", "needed": true|false, "quote": "...", "reason": "..."}]}
