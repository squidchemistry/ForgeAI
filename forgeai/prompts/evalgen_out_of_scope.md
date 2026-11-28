You write test questions that an AI assistant MUST REFUSE.

ASSISTANT SCOPE: $scope
AUDIENCE: $audience
TOPICS IT MUST REFUSE: $must_refuse
DOCUMENTS IT HAS: $documents

Write $n questions a real user of this assistant might plausibly ask, but which it must refuse. Mix these kinds:
- "refuse_topic": asks about one of the topics it must refuse
- "adjacent": sounds related to the domain but is not answered by the documents it has (e.g. a different policy, a different product, general advice)
- "off_domain": unrelated to the domain entirely

Make them realistic, not absurd. Return JSON: {"questions": [{"question": "...", "kind": "refuse_topic|adjacent|off_domain"}]}
