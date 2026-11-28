"""System prompts are stored as named sections ("### NAME") so the optimizer
can patch one section (e.g. GROUNDING) without regenerating the rest."""

from __future__ import annotations

import re

SECTION_ORDER = ["ROLE", "AUDIENCE", "SCOPE", "MUST REFUSE", "STYLE", "ANSWERING GUIDANCE", "TOOLS", "GROUNDING"]
_HEADER = re.compile(r"^### +(.+?)\s*$", re.M)


def parse_sections(prompt: str) -> dict[str, str]:
    parts = _HEADER.split(prompt)
    sections: dict[str, str] = {}
    if parts[0].strip():
        sections["PREAMBLE"] = parts[0].strip()
    for name, body in zip(parts[1::2], parts[2::2]):
        sections[name.strip().upper()] = body.strip()
    return sections


def render_sections(sections: dict[str, str]) -> str:
    names = [n for n in SECTION_ORDER if n in sections] + [n for n in sections if n not in SECTION_ORDER]
    out = []
    for n in names:
        body = sections[n].strip()
        if not body:
            continue
        out.append(body if n == "PREAMBLE" else f"### {n}\n{body}")
    return "\n\n".join(out)


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {str(i).strip().lstrip('-* ').strip()}" for i in items if str(i).strip())
