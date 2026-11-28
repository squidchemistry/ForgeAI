"""Render the synthesised markdown sources in demos/*/source_md/ to PDFs in demos/*/docs/.

The factory reads the PDFs (not the markdown), so the PDF loader is exercised on real files.
Supports the subset of markdown the sources use: '#'/'##' headings, '- ' bullets, paragraphs.

Run:  python demos/render_pdfs.py      (needs `pip install fpdf2`)
"""

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).parent


def _latin1(text: str) -> str:
    # Core PDF fonts are latin-1 only; normalise the few non-latin-1 characters we might use.
    for a, b in {"–": "-", "—": "-", "‘": "'", "’": "'",
                 "“": '"', "”": '"', "•": "-"}.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


def render(md_path: Path, pdf_path: Path) -> None:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(20, 18, 20)
    pdf.add_page()
    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = _latin1(raw.rstrip())
        if not line:
            pdf.ln(2)
        elif line.startswith("# "):
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(0, 8, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, line[3:], new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("- "):
            pdf.set_font("Helvetica", "", 10.5)
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(0, 5.5, "-  " + line[2:], new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 10.5)
            pdf.multi_cell(0, 5.5, line, new_x="LMARGIN", new_y="NEXT")
    pdf.set_creator("ForgeAI demo synthesis")
    pdf.set_title(md_path.stem)
    pdf.output(str(pdf_path))


def main() -> None:
    for src_dir in sorted(ROOT.glob("*/source_md")):
        out_dir = src_dir.parent / "docs"
        out_dir.mkdir(exist_ok=True)
        for md in sorted(src_dir.glob("*.md")):
            out = out_dir / (md.stem + ".pdf")
            render(md, out)
            print("wrote", out.relative_to(ROOT.parent))


if __name__ == "__main__":
    main()
