"""Run directory layout. Every artifact of a factory run lands here and is
committed for the demos.

runs/<name>/
  brief.txt
  answers.yaml             (if supplied)
  requirements.json
  agent.v0.json ...        (every iteration's definition)
  agent.json               (final, loadable by `forge chat`)
  evals.json
  results/iter_<n>.json    (CaseResult list incl. traces)
  scorecards.json
  changelog.json
  usage.json
  report.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class RunDir:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "results").mkdir(exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / name

    def save(self, name: str, obj: Any) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, BaseModel):
            text = obj.model_dump_json(indent=2)
        elif isinstance(obj, list) and obj and isinstance(obj[0], BaseModel):
            text = json.dumps([o.model_dump(mode="json") for o in obj], indent=2)
        elif isinstance(obj, str):
            text = obj
        else:
            text = json.dumps(obj, indent=2, default=str)
        p.write_text(text, encoding="utf-8")
        return p

    def load_json(self, name: str) -> Any:
        return json.loads(self.path(name).read_text(encoding="utf-8"))
