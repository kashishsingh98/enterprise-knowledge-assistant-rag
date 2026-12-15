"""DOCX renderer (python-docx). Real heading styles give section metadata to loaders."""
from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips

from . import model as m

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
SLATE = RGBColor(0x2F, 0x4F, 0x6F)
GREY = RGBColor(0x5A, 0x65, 0x73)
FONT = "Arial"
PAGE_W, PAGE_H = 21.0, 29.7
MARGIN_X = 2.0
CONTENT_W = PAGE_W - 2 * MARGIN_X  # cm


# ---- low-level XML helpers ---------------------------------------------------

def _font(style, size: float, bold: bool | None = None, color: RGBColor | None = None) -> None:
    style.font.name = FONT
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rfonts.attrib.pop(qn(f"w:{attr}"), None)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), FONT)


def _shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _par_border(par, side: str, color: str = "B8C4D2") -> None:
    p_pr = par._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    el = OxmlElement(f"w:{side}")
    for k, v in (("val", "single"), ("sz", "6"), ("space", "4"), ("color", color)):
        el.set(qn(f"w:{k}"), v)
    bdr.append(el)
    p_pr.append(bdr)


def _field(par, instr: str) -> None:
    def fld(kind: str):
        run = par.add_run()
        ch = OxmlElement("w:fldChar")
        ch.set(qn("w:fldCharType"), kind)
        run._r.append(ch)

    fld("begin")
    run = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    run._r.append(it)
    fld("separate")
    par.add_run("1")
    fld("end")


def _runs(par, text: str, size: float | None = None, color: RGBColor | None = None, bold_all: bool = False) -> None:
    for chunk, bold in m.split_bold(text):
        r = par.add_run(chunk)
        r.bold = True if (bold or bold_all) else None
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color


def _table_borders(table, color: str = "B8C4D2") -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", color)):
            el.set(qn(f"w:{k}"), v)
        borders.append(el)
    tbl_pr.append(borders)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    mar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 50), ("left", 100), ("bottom", 50), ("right", 100)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(w))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def _row_flags(row, header: bool) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))
    if header:
        tr_pr.append(OxmlElement("w:tblHeader"))


def _widths(weights, n: int) -> list[float]:
    w = weights or tuple([1.0] * n)
    return [CONTENT_W * x / sum(w) for x in w]


def _make_table(d, headers, rows, weights, label_col: bool = False):
    """Build a bordered table whose rows stay together (keep-with-next on all but the last row)."""
    n = len(headers) if headers else len(rows[0])
    widths = _widths(weights, n)
    total_rows = len(rows) + (1 if headers else 0)
    tbl = d.add_table(rows=total_rows, cols=n)
    tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl.autofit = False
    _table_borders(tbl)
    r_i = 0
    if headers:
        _row_flags(tbl.rows[0], header=True)
        for c, htxt in enumerate(headers):
            cell = tbl.cell(0, c)
            _shade(cell, "1F3A5F")
            _runs(cell.paragraphs[0], htxt, size=9, color=RGBColor(0xFF, 0xFF, 0xFF), bold_all=True)
        r_i = 1
    for r, row in enumerate(rows):
        _row_flags(tbl.rows[r_i + r], header=False)
        for c, txt in enumerate(row):
            cell = tbl.cell(r_i + r, c)
            if label_col and c == 0:
                _shade(cell, "E8EEF5")
                _runs(cell.paragraphs[0], txt, size=9, color=NAVY, bold_all=True)
            else:
                _runs(cell.paragraphs[0], txt, size=9)
            if not headers and not label_col and r % 2 == 1:
                _shade(cell, "F5F8FB")
        if headers and r % 2 == 1:
            for c in range(n):
                _shade(tbl.cell(r_i + r, c), "F5F8FB")
    for c, w in enumerate(widths):
        tbl.columns[c].width = Cm(w)  # writes <w:gridCol>, which fixed-layout tables obey
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(int(sum(widths) / 2.54 * 1440)))
    tbl_w.set(qn("w:type"), "dxa")
    old_w = tbl._tbl.tblPr.find(qn("w:tblW"))
    if old_w is not None:
        tbl._tbl.tblPr.remove(old_w)
    tbl._tbl.tblPr.append(tbl_w)
    for ri, row in enumerate(tbl.rows):
        for c, cell in enumerate(row.cells):
            cell.width = Cm(widths[c])
            for par in cell.paragraphs:
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.space_before = Pt(0)
                par.paragraph_format.keep_with_next = ri < len(tbl.rows) - 1
    return tbl


def _own_tabs(par) -> None:
    """Right-align at the content edge; clear the Header/Footer style's default centre/right stops."""
    ts = par.paragraph_format.tab_stops
    ts.clear_all()
    ts.add_tab_stop(Twips(4680), WD_TAB_ALIGNMENT.CLEAR)
    ts.add_tab_stop(Twips(9360), WD_TAB_ALIGNMENT.CLEAR)
    ts.add_tab_stop(Cm(CONTENT_W), WD_TAB_ALIGNMENT.RIGHT)


# ---- document ------------------------------------------------------------------

def _setup(d: Document, doc: m.Doc) -> None:
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(PAGE_W), Cm(PAGE_H)
    sec.left_margin = sec.right_margin = Cm(MARGIN_X)
    sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.3)
    sec.header_distance, sec.footer_distance = Cm(1.1), Cm(1.0)

    st = d.styles
    _font(st["Normal"], 10)
    st["Normal"].paragraph_format.space_after = Pt(6)
    st["Normal"].paragraph_format.line_spacing = 1.12
    _font(st["Title"], 21, bold=True, color=NAVY)
    _font(st["Heading 1"], 13, bold=True, color=NAVY)
    st["Heading 1"].paragraph_format.space_before = Pt(14)
    st["Heading 1"].paragraph_format.space_after = Pt(5)
    st["Heading 1"].paragraph_format.keep_with_next = True
    _font(st["Heading 2"], 11, bold=True, color=SLATE)
    st["Heading 2"].paragraph_format.space_before = Pt(8)
    st["Heading 2"].paragraph_format.space_after = Pt(3)
    st["Heading 2"].paragraph_format.keep_with_next = True
    _font(st["List Bullet"], 10)
    st["List Bullet"].paragraph_format.space_after = Pt(3)
    _font(st["Header"], 8.5, color=GREY)
    _font(st["Footer"], 8.5, color=GREY)

    # Header: brand left, disclaimer right.
    hp = sec.header.paragraphs[0]
    _own_tabs(hp)
    r = hp.add_run("Acme Corp")
    r.bold = True
    r.font.color.rgb = NAVY
    hp.add_run("\t" + m.DISCLAIMER)
    _par_border(hp, "bottom")
    # Footer: identity left, page X of Y right.
    fp = sec.footer.paragraphs[0]
    _own_tabs(fp)
    fp.add_run(f"{doc.doc_id} | {doc.title} | Version {doc.version}\tPage ")
    _field(fp, "PAGE")
    fp.add_run(" of ")
    _field(fp, "NUMPAGES")
    _par_border(fp, "top")

    cp = d.core_properties
    fixed = dt.datetime(*m.FIXED_DATETIME)
    cp.author = cp.last_modified_by = m.AUTHOR
    cp.title = f"{doc.title} ({doc.doc_id})"
    cp.subject = f"{doc.doc_id} v{doc.version}"
    cp.keywords = f"{doc.doc_id}, Acme Corp, fictional sample"
    cp.comments = m.DISCLAIMER
    cp.category = "Policy"
    cp.language = "en-US"
    cp.created = cp.modified = cp.last_printed = fixed
    cp.revision = 1


def _build(doc: m.Doc) -> Document:
    d = Document()
    _setup(d, doc)
    eyebrow = d.add_paragraph()
    _runs(eyebrow, "ACME CORP", size=9, color=GREY, bold_all=True)
    eyebrow.paragraph_format.space_after = Pt(2)
    d.add_paragraph(doc.title, style="Title")
    _make_table(d, None, [tuple(r) for r in doc.control_rows()], (3.6, CONTENT_W - 3.6), label_col=True)
    d.add_paragraph().paragraph_format.space_after = Pt(0)

    items = m.numbered(doc.blocks)
    for i, (blk, label) in enumerate(items):
        nxt = items[i + 1][0] if i + 1 < len(items) else None
        if isinstance(blk, m.H1):
            d.add_heading(f"{label} {blk.text}", level=1)
        elif isinstance(blk, m.H2):
            d.add_heading(f"{label} {blk.text}", level=2)
        elif isinstance(blk, m.P):
            par = d.add_paragraph()
            _runs(par, blk.text)
            if isinstance(nxt, m.Table):
                par.paragraph_format.keep_with_next = True
        elif isinstance(blk, m.Bullets):
            for item in blk.items:
                _runs(d.add_paragraph(style="List Bullet"), item)
        elif isinstance(blk, m.Table):
            _make_table(d, blk.headers, list(blk.rows), blk.widths)
            d.add_paragraph().paragraph_format.space_after = Pt(2)
    return d


def write_docx(path: Path, doc: m.Doc) -> None:
    buf = io.BytesIO()
    _build(doc).save(buf)
    buf.seek(0)
    out = io.BytesIO()
    # Normalise ZIP entry order and timestamps so output is byte-identical between runs.
    with zipfile.ZipFile(buf) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for name in sorted(zin.namelist()):
            info = zipfile.ZipInfo(name, date_time=m.FIXED_DATETIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zout.writestr(info, zin.read(name))
    path.write_bytes(out.getvalue())
