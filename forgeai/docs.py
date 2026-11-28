"""Document loading, corpus profiling and chunking.

doc_id is always the path relative to the docs folder (forward slashes), so
citations and eval expectations are stable across machines.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED = {".pdf", ".docx", ".md", ".txt", ".csv"}


@dataclass
class Document:
    doc_id: str
    path: Path
    kind: str
    text: str
    rows: list[dict[str, str]] | None = None  # CSV only

    @property
    def columns(self) -> list[str]:
        return list(self.rows[0].keys()) if self.rows else []


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)


def _read_docx(path: Path) -> str:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n\n".join(parts)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def row_to_text(row: dict[str, str]) -> str:
    return "; ".join(f"{k}: {v}" for k, v in row.items() if v)


def load_documents(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Docs folder not found: {folder}")
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        doc_id = path.relative_to(folder).as_posix()
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                docs.append(Document(doc_id, path, "pdf", _read_pdf(path)))
            elif ext == ".docx":
                docs.append(Document(doc_id, path, "docx", _read_docx(path)))
            elif ext == ".csv":
                rows = _read_csv(path)
                docs.append(Document(doc_id, path, "csv", "\n".join(row_to_text(r) for r in rows), rows=rows))
            else:
                docs.append(Document(doc_id, path, ext[1:], path.read_text(encoding="utf-8", errors="replace")))
        except Exception as e:  # one bad file must not kill an unattended run
            print(f"[warn] skipping {doc_id}: {e}")
    return docs


_HEADING = re.compile(r"^(#{1,4}\s+.+|\d+(\.\d+)*\.?\s+[A-Z].{2,70}|[A-Z][A-Z &/\-]{3,70})$")


def extract_headings(text: str, limit: int = 15) -> list[str]:
    """Cheap section-title detection (markdown #, '3.2 Title', ALL CAPS lines)."""
    seen, out = set(), []
    for line in text.splitlines():
        line = line.strip()
        if 3 < len(line) <= 80 and _HEADING.match(line):
            h = line.lstrip("#").strip()
            if h.lower() not in seen:
                seen.add(h.lower())
                out.append(h)
                if len(out) >= limit:
                    break
    return out


def profile_corpus(docs: list[Document], preview_chars: int = 400) -> list[dict[str, Any]]:
    """Compact description of the corpus for intake / tool gating prompts."""
    out = []
    for d in docs:
        entry: dict[str, Any] = {"doc_id": d.doc_id, "kind": d.kind, "chars": len(d.text)}
        if d.kind == "csv":
            entry["columns"] = d.columns
            entry["rows"] = len(d.rows or [])
            entry["sample_rows"] = (d.rows or [])[:3]
        else:
            entry["headings"] = extract_headings(d.text)
            entry["preview"] = re.sub(r"\s+", " ", d.text[:preview_chars]).strip()
        out.append(entry)
    return out


def corpus_digest(docs: list[Document], max_chars: int = 6000) -> str:
    """Profile as compact JSON lines, shrinking previews until it fits a prompt budget."""
    import json

    for preview in (400, 200, 80, 0):
        lines = []
        for p in profile_corpus(docs, preview):
            if not preview:
                p.pop("preview", None)
            lines.append(json.dumps(p, ensure_ascii=False))
        text = "\n".join(lines)
        if len(text) <= max_chars:
            return text
    return text[:max_chars] + "\n... (truncated)"


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

_SENT = re.compile(r"(?<=[.!?])\s+")


def _split_long(paragraph: str, size: int) -> list[str]:
    pieces, cur = [], ""
    for sent in _SENT.split(paragraph):
        while len(sent) > size:  # pathological: no sentence breaks
            pieces.append(sent[:size])
            sent = sent[size:]
        if len(cur) + len(sent) + 1 > size and cur:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def _tail(text: str, n: int) -> str:
    if n <= 0 or len(text) <= n:
        return "" if n <= 0 else text
    cut = text[-n:]
    space = cut.find(" ")
    return cut[space + 1 :] if 0 <= space < len(cut) - 1 else cut


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    paras: list[str] = []
    for p in re.split(r"\n\s*\n", text):
        p = re.sub(r"[ \t]+", " ", p).strip()
        if p:
            paras.extend(_split_long(p, size) if len(p) > size else [p])
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > size:
            chunks.append(cur)
            cur = (_tail(cur, overlap) + "\n\n" + p).strip()
        else:
            cur = f"{cur}\n\n{p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def chunk_csv(doc: Document, size: int) -> list[str]:
    """Pack whole rows; never split a row across chunks."""
    header = f"[{doc.doc_id}] columns: {', '.join(doc.columns)}"
    chunks, cur = [], header
    for row in doc.rows or []:
        line = row_to_text(row)
        if len(cur) + len(line) + 1 > size and cur != header:
            chunks.append(cur)
            cur = header
        cur = f"{cur}\n{line}"
    if cur != header:
        chunks.append(cur)
    return chunks


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in docs:
        texts = chunk_csv(d, size) if d.kind == "csv" else chunk_text(d.text, size, overlap)
        for i, t in enumerate(texts):
            chunks.append(Chunk(f"{d.doc_id}#{i}", d.doc_id, t, {"index": i, "kind": d.kind}))
    return chunks
