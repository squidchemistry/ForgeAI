You are improving one section of an AI assistant's system prompt. The assistant answers questions only from retrieved document passages.

FAILURE TYPE: $category ($category_help)

CURRENT "$section" SECTION:
$current

EXAMPLES OF FAILURES (question / what the assistant did / what the grader found):
$examples

Rewrite the "$section" section so that this TYPE of failure stops happening in general.
Rules:
- Write general rules. Do NOT mention the example questions, their topics, names or numbers - the assistant will be tested on different questions.
- Keep everything in the current section that is still correct.
- At most 8 short bullet points, each starting with "- ".

Return JSON: {"section": "- ...\n- ..."}
