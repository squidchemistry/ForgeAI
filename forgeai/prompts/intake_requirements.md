You are writing the requirements document for an AI assistant that will answer questions ONLY from the documents profiled below.

BRIEF:
$brief

CLARIFICATIONS (question -> answer):
$qa

DOCUMENTS (profile):
$corpus

Fill in:
- agent_name: short kebab-case name, e.g. "hr-policy-assistant"
- scope: 1-3 sentences on what the assistant does and for whom
- audience: who will use it
- tone: how it should sound, e.g. "friendly, precise, plain English"
- must_answer: 3-10 topics the brief REQUIRES the assistant to answer. Each is a short noun phrase (2-6 words) naming a subject users will ask about, e.g. "annual leave carry-over". Take them from the brief and the clarifications. Split broad requests into specific topics. Include every topic the brief asks for EVEN IF the documents do not seem to cover it - a later step checks coverage.
- must_refuse: topics the assistant must decline, taken from the brief and clarifications, e.g. "legal advice", "questions about individual employees". Short noun phrases. If the brief bans an ACTION within an answerable topic (e.g. "never reveal anyone's password" while password rules are answerable), phrase it as that action ("revealing anyone's password"), not as the whole topic.

Return JSON only.
