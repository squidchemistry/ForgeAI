"""Factory stages. Each stage is a pure-ish function: inputs in, artifact out.

    intake        -> Requirements                 (req 1)
    groundability -> Requirements (annotated)     (req 2)
    generator     -> AgentDefinition              (req 3)
    evalgen       -> EvalSet                      (req 4)
    judge         -> list[CaseResult], Scorecard  (req 5)
    optimizer     -> AgentDefinition, changelog   (req 6)
    report        -> report.md                    (req 7)
"""
