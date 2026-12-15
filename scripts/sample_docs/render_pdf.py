"""PDF renderer (ReportLab, invariant mode => byte-identical output)."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer
from reportlab.platypus import Table as RLTable
from reportlab.platypus import TableStyle

from . import model as m

NAVY = colors.HexColor("#1F3A5F")
SLATE = colors.HexColor("#2F4F6F")
GREY = colors.HexColor("#5A6573")
LIGHT = colors.HexColor("#E8EEF5")
ZEBRA = colors.HexColor("#F5F8FB")
LINE = colors.HexColor("#B8C4D2")

MARGIN_X = 2.0 * cm
MARGIN_TOP = 2.5 * cm
MARGIN_BOTTOM = 2.3 * cm
CONTENT_W = A4[0] - 2 * MARGIN_X
# The usual bullet (U+2022) is encoded so that PDF text extraction yields the control character DEL (0x7f);
# an en dash extracts cleanly and reads as a normal list marker.
BULLET = "\u2013"


def _styles() -> dict[str, ParagraphStyle]:
    base = dict(fontName="Helvetica", textColor=colors.HexColor("#1A1A1A"))
    s = {
        "eyebrow": ParagraphStyle("eyebrow", fontName="Helvetica-Bold", fontSize=9, leading=12,
                                  textColor=GREY, spaceAfter=2),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=21, leading=26,
                                textColor=NAVY, spaceAfter=10),
        "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=NAVY,
                             spaceBefore=13, spaceAfter=5, keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=SLATE,
                             spaceBefore=7, spaceAfter=3, keepWithNext=1),
        "body": ParagraphStyle("body", fontSize=10, leading=14.2, spaceAfter=6, allowWidows=0, allowOrphans=0, **base),
        "bullet": ParagraphStyle("bullet", fontSize=10, leading=14.2, spaceAfter=3, leftIndent=16,
                                 bulletIndent=5, allowWidows=0, allowOrphans=0, **base),
        "cell": ParagraphStyle("cell", fontSize=9, leading=12, **base),
        "cell_head": ParagraphStyle("cell_head", fontName="Helvetica-Bold", fontSize=9, leading=12,
                                    textColor=colors.white),
        "cell_label": ParagraphStyle("cell_label", fontName="Helvetica-Bold", fontSize=9, leading=12,
                                     textColor=NAVY),
    }
    s["body_keep"] = ParagraphStyle("body_keep", parent=s["body"], keepWithNext=1)
    return s


def _rl(text: str) -> str:
    """Escape for ReportLab mini-HTML and convert **bold**."""
    out = []
    for chunk, bold in m.split_bold(text):
        esc = chunk.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        out.append(f"<b>{esc}</b>" if bold else esc)
    return "".join(out)


def _col_widths(weights: tuple[float, ...] | None, n: int) -> list[float]:
    w = weights or tuple([1.0] * n)
    total = sum(w)
    return [CONTENT_W * x / total for x in w]


def _table(blk: m.Table, st: dict[str, ParagraphStyle]) -> RLTable:
    data = [[Paragraph(_rl(h), st["cell_head"]) for h in blk.headers]]
    for row in blk.rows:
        data.append([Paragraph(_rl(c), st["cell"]) for c in row])
    tbl = RLTable(data, colWidths=_col_widths(blk.widths, len(blk.headers)), repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for r in range(1, len(data)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), ZEBRA))
    tbl.setStyle(TableStyle(style))
    return tbl


def _control_block(doc: m.Doc, st: dict[str, ParagraphStyle]) -> RLTable:
    data = [[Paragraph(_rl(k), st["cell_label"]), Paragraph(_rl(v), st["cell"])] for k, v in doc.control_rows()]
    tbl = RLTable(data, colWidths=[3.6 * cm, CONTENT_W - 3.6 * cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.75, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return tbl


def _story(doc: m.Doc) -> list:
    st = _styles()
    story: list = [
        Paragraph("ACME CORP", st["eyebrow"]),
        Paragraph(_rl(doc.title), st["title"]),
        _control_block(doc, st),
        Spacer(1, 4),
    ]
    items = m.numbered(doc.blocks)
    for i, (blk, label) in enumerate(items):
        nxt = items[i + 1][0] if i + 1 < len(items) else None
        if isinstance(blk, m.H1):
            story.append(Paragraph(f"{label} {_rl(blk.text)}", st["h1"]))
        elif isinstance(blk, m.H2):
            story.append(Paragraph(f"{label} {_rl(blk.text)}", st["h2"]))
        elif isinstance(blk, m.P):
            # A paragraph that introduces a table must stay on the same page as the table.
            style = st["body_keep"] if isinstance(nxt, m.Table) else st["body"]
            story.append(Paragraph(_rl(blk.text), style))
        elif isinstance(blk, m.Bullets):
            for item in blk.items:
                story.append(Paragraph(_rl(item), st["bullet"], bulletText=BULLET))
            story.append(Spacer(1, 3))
        elif isinstance(blk, m.Table):
            tbl = _table(blk, st)
            story.append(KeepTogether([tbl]) if len(blk.rows) <= 12 else tbl)
            story.append(Spacer(1, 8))
    return story


def _canvas_class(doc: m.Doc):
    """Canvas that knows the total page count so the footer can print 'Page X of Y'."""

    class NumberedCanvas(canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_states: list[dict] = []

        def showPage(self):  # noqa: N802 (ReportLab API)
            self._saved_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved_states)
            for state in self._saved_states:
                self.__dict__.update(state)
                self._chrome(total)
                super().showPage()
            super().save()

        def _chrome(self, total: int) -> None:
            w, h = A4
            self.saveState()
            # Header
            self.setFont("Helvetica-Bold", 8.5)
            self.setFillColor(NAVY)
            self.drawString(MARGIN_X, h - 1.35 * cm, "Acme Corp")
            self.setFont("Helvetica", 8)
            self.setFillColor(GREY)
            self.drawRightString(w - MARGIN_X, h - 1.35 * cm, m.DISCLAIMER)
            self.setStrokeColor(LINE)
            self.setLineWidth(0.6)
            self.line(MARGIN_X, h - 1.55 * cm, w - MARGIN_X, h - 1.55 * cm)
            # Footer
            self.line(MARGIN_X, 1.65 * cm, w - MARGIN_X, 1.65 * cm)
            self.drawString(MARGIN_X, 1.15 * cm, f"{doc.doc_id} | {doc.title} | Version {doc.version}")
            self.drawRightString(w - MARGIN_X, 1.15 * cm, f"Page {self._pageNumber} of {total}")
            self.restoreState()

    return NumberedCanvas


def write_pdf(path: Path, doc: m.Doc) -> None:
    pdf = SimpleDocTemplate(
        str(path), pagesize=A4, invariant=1,
        leftMargin=MARGIN_X, rightMargin=MARGIN_X, topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
        title=f"{doc.title} ({doc.doc_id})", author=m.AUTHOR, subject=f"{doc.doc_id} v{doc.version}",
        keywords=f"{doc.doc_id}, Acme Corp, fictional sample", creator="generate_sample_docs.py",
    )
    pdf.build(_story(doc), canvasmaker=_canvas_class(doc))
