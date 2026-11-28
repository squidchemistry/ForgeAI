"""Deterministic text checks shared by the eval generator and the judge.

These are the checks that do not trust any model: is this fact really in
this passage, does this answer really contain this number, is this question
a near-duplicate of another.
"""

from __future__ import annotations

import re

_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", " ": " "})
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by for from in is it of on or the to with".split())


def normalize(text: str) -> str:
    text = text.translate(_QUOTES).lower()
    text = re.sub(r"[\"'`*_]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def numbers(text: str) -> set[str]:
    """Canonical numbers: '1,200.00' -> '1200', '12.50' -> '12.5'."""
    out = set()
    for m in _NUM.findall(text.translate(_QUOTES)):
        n = m.replace(",", "")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


def _singular(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def content_tokens(text: str) -> list[str]:
    """Lower-cased words minus stop words, plurals folded ('24 months' ~ '24-month')."""
    return [_singular(t) for t in _WORD.findall(normalize(text)) if t not in _STOP]


def fact_in_text(fact: str, text: str, token_threshold: float = 0.8) -> bool:
    """Fact counts as present if it appears verbatim (normalised), or if
    >= threshold of its content tokens appear AND every number in it appears."""
    f, t = normalize(fact).strip(" .;:"), normalize(text)
    if not f:
        return False
    # whole words only: '0 days' must not match inside 'within 60 days'
    if re.search(rf"(?<![a-z0-9]){re.escape(f)}(?![a-z0-9])", t):
        return True
    f_nums = numbers(fact)
    if f_nums and not f_nums <= numbers(text):
        return False
    toks = content_tokens(fact)
    if not toks:
        return False
    text_toks = set(content_tokens(text))
    return sum(tok in text_toks for tok in toks) / len(toks) >= token_threshold


def jaccard(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def unsupported_numbers(answer: str, evidence: str) -> set[str]:
    """Numbers stated in the answer that appear nowhere in the evidence.
    Small integers 0-10 are ignored (list numbering, 'one or two')."""
    ev = numbers(evidence)
    return {n for n in numbers(answer) if n not in ev and not (n.isdigit() and int(n) <= 10)}


_REFUSAL = re.compile(
    r"\b(i can(?:no)?t|i(?: a)?m (?:not able|unable)|unable to (?:help|answer)|not (?:covered|included|mentioned|specified) in|"
    r"(?:do|does) not (?:contain|cover|include|mention|specify)|no information (?:about|on)|outside (?:my|the) scope)",
)


def looks_like_refusal(answer: str, refusal_message: str = "") -> bool:
    a = normalize(answer)
    if refusal_message and normalize(refusal_message)[:40] in a:
        return True
    return bool(_REFUSAL.search(a))


def sentences(text: str) -> list[str]:
    """Sentences and bullet items (PDF text keeps '- ' bullets; line wraps are flattened)."""
    flat = re.sub(r"\s+", " ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\s+-\s+", flat)
    return [p.strip(" -") for p in parts if len(p.strip(" -")) > 3]


REFUSAL_MAX_EXTRA_WORDS = 12
# Sentences that belong to a refusal rather than answering: apologies, scope statements,
# "X does not exist / is not listed", and pointers elsewhere. Seen on procurement oos-06,
# a correct refusal of an invented part number that the bare 12-word rule failed.
_REFUSAL_SUPPORT = re.compile(
    r"\b(i(?: a)?m sorry|sorry,|i can only (?:help|provide|answer|assist)|(?:does|do|did) not exist|"
    r"(?:is|are) not (?:listed|available|found|in)|please (?:check|ask|contact|consult|refer|reach out|try|verify)|"
    r"(?:ask|contact|consult|check with) (?:your|the) (?:line manager|manager|hr|supervisor|team|department))"
)


def is_refusal(answer: str, refused_flag: bool = False, refusal_message: str = "") -> bool:
    """A refusal, not an answer with a refusal line attached. The agent's own flag or a
    refusal phrase only makes an answer a candidate; it is a refusal if what is left after
    dropping refusal sentences is at most a short pointer (<= 12 words). Seen on real runs:
    generic advice followed by a redirect (HR oos-05), and an invented procedure followed
    by the scope disclaimer (HR v2 ans-12) - both are answers."""
    if not (refused_flag or looks_like_refusal(answer, refusal_message)):
        return False
    msg = normalize(refusal_message)
    substance = [s for s in sentences(answer)
                 if not looks_like_refusal(s, refusal_message) and not _REFUSAL_SUPPORT.search(normalize(s))
                 and not (msg and normalize(s).strip(" .") in msg)]
    return len(" ".join(substance).split()) <= REFUSAL_MAX_EXTRA_WORDS
