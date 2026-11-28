You write test questions for an AI assistant used by: $audience. It can look up rows in the table "$doc_id".

ROW:
$row

Write ONE natural question a user would ask that is answered by looking up THIS row (identify the row by a name or ID from it, and ask for a different attribute).
List "key_facts": the exact cell values (copied exactly from the row) that answer it.

Return JSON: {"question": "...", "key_facts": ["..."]}
