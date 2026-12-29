"""Helpers to build Elsevier-style Word manuscripts with python-docx.

Native Word equations (LaTeX -> MathML -> OMML via Office's MML2OMML.XSL), three-line tables,
custom heading styles at body-text outline level (no collapse arrows in Word), numbered
references in order of first citation, line numbering, 12 pt text.
"""
import copy
import html
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor
from lxml import etree
import latex2mathml.converter

XSL = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")
_xslt = etree.XSLT(etree.parse(str(XSL)))
FONT = "Times New Roman"


# ----------------------------------------------------------------------------- document setup
def new_document(line_numbers=True, spacing=1.5):
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.element.rPr.rFonts.set(qn("w:cs"), FONT)
    pf = st.paragraph_format
    pf.line_spacing = spacing
    pf.space_after = Pt(6)
    pf.space_before = Pt(0)
    for name, size, bold, italic, before in (("Head1", 12, True, False, 12), ("Head2", 12, True, True, 10),
                                             ("Head3", 12, False, True, 8)):
        s = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        s.base_style = st
        s.font.size = Pt(size); s.font.bold = bold; s.font.italic = italic
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
        ppr = s.element.get_or_add_pPr()
        ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "9")   # body text: no collapse arrow
        ppr.append(ol)
    cap = doc.styles.add_style("CaptionX", WD_STYLE_TYPE.PARAGRAPH)
    cap.base_style = st
    cap.font.size = Pt(11)
    cap.paragraph_format.space_after = Pt(10)
    cap.paragraph_format.line_spacing = 1.15
    tb = doc.styles.add_style("TableText", WD_STYLE_TYPE.PARAGRAPH)
    tb.base_style = st
    tb.font.size = Pt(9.5)
    tb.paragraph_format.line_spacing = 1.0
    tb.paragraph_format.space_after = Pt(0)
    if line_numbers:
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "283")
        sec._sectPr.insert(0, ln) if False else _insert_sect(sec._sectPr, ln)
    add_page_numbers(sec)
    return doc


def _insert_sect(sectPr, el):
    # w:lnNumType must come after w:pgMar / before w:cols in CT_SectPr order
    cols = sectPr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(el)
    else:
        sectPr.append(el)


def add_page_numbers(sec):
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind); r._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
    r.font.size = Pt(10)


# ----------------------------------------------------------------------------- inline markup
_TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\}|\$.+?\$)")


def add_runs(p, text, size=None, bold=None, italic=None):
    """Mini markup: **bold**, *italic*, ^{sup}, _{sub}, $latex$ inline math."""
    if text.startswith("$"):
        p.add_run("​")      # keeps a leading equation inline (Word centres math-only paragraphs)
    for part in _TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        elif part.startswith("^{"):
            r = p.add_run(part[2:-1]); r.font.superscript = True
        elif part.startswith("_{"):
            r = p.add_run(part[2:-1]); r.font.subscript = True
        elif part.startswith("$"):
            p._p.append(omml(part[1:-1]))
            continue
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
        if bold is not None and not part.startswith("**"):
            r.bold = bold
        if italic is not None and not part.startswith("*"):
            r.italic = italic
    return p


def para(doc, text, style=None, align="justify", size=None, bold=None, italic=None, indent=False, after=None):
    p = doc.add_paragraph(style=style)
    if align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "left":
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    add_runs(p, text, size=size, bold=bold, italic=italic)
    return p


def heading(doc, text, level=1):
    return para(doc, text, style=f"Head{level}", align="left")


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ----------------------------------------------------------------------------- equations
def omml(latex):
    latex = re.sub(r"\\(min|max)(?![a-zA-Z])", r"\\mathrm{\1}", latex)
    mml = latex2mathml.converter.convert(latex)
    tree = etree.fromstring(mml.encode())
    res = _xslt(tree)
    el = res.getroot()
    from docx.oxml import parse_xml
    return parse_xml(etree.tostring(el))


def equation(doc, latex, number=None):
    """Display equation, centred, with right-aligned number using a tab stop."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)
    sec = doc.sections[-1]
    width = sec.page_width - sec.left_margin - sec.right_margin
    ts = p.paragraph_format.tab_stops
    from docx.enum.text import WD_TAB_ALIGNMENT
    ts.add_tab_stop(int(width / 2), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    m = omml(latex)
    # use inline oMath (not oMathPara) so the tab-stop layout works
    if m.tag == qn("m:oMathPara"):
        m = m.find(qn("m:oMath"))
    p._p.append(m)
    if number is not None:
        p.add_run(f"\t({number})")
    return p


# ----------------------------------------------------------------------------- tables
def _border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, val in kw.items():
        e = b.find(qn(f"w:{edge}"))
        if e is None:
            e = OxmlElement(f"w:{edge}"); b.append(e)
        e.set(qn("w:val"), "single" if val else "nil")
        if val:
            e.set(qn("w:sz"), str(val)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")


def three_line_table(doc, caption, header, rows, widths=None, note=None, align=None, font=9.5):
    """Caption above, top rule (1.5 pt), header rule (0.75 pt), bottom rule (1.5 pt); no vertical lines."""
    cp = para(doc, caption, style="CaptionX", align="left", after=4)
    cp.paragraph_format.keep_with_next = True
    ncol = len(header)
    t = doc.add_table(rows=1 + len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    tb = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); tb.append(e)
    tblPr.append(tb)
    for i, row in enumerate([header] + rows):
        for j, txt in enumerate(row):
            c = t.cell(i, j)
            c.paragraphs[0].style = doc.styles["TableText"]
            a = (align[j] if align else ("left" if j == 0 else "center"))
            c.paragraphs[0].alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                                         "right": WD_ALIGN_PARAGRAPH.RIGHT}[a]
            add_runs(c.paragraphs[0], str(txt), size=font, bold=True if i == 0 else None)
            if i < len(rows):
                c.paragraphs[0].paragraph_format.keep_with_next = True   # keep the table on one page
            if widths:
                c.width = Cm(widths[j])
            kw = {}
            if i == 0:
                kw.update(top=12, bottom=6)
            if i == len(rows):
                kw.update(bottom=12)
            if kw:
                _border(c, **kw)
        # prevent rows splitting across pages
        trPr = t.rows[i]._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if i == 0:
            th = OxmlElement("w:tblHeader"); trPr.append(th)
    if note:
        para(doc, note, style="TableText", align="justify", size=9, after=10)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


# ----------------------------------------------------------------------------- figures
def figure(doc, path, caption, width_cm=16.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    para(doc, caption, style="CaptionX", align="justify")


# ----------------------------------------------------------------------------- references
def fix_text(s):
    s = html.unescape(s)
    try:
        s2 = s.encode("cp1252").decode("utf-8")
        s = s2
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return s.replace("\u2010", "-").replace("  ", " ").strip()


def format_ref(r):
    """Elsevier numbered style: A. Author, B. Author, Title, Journal Vol (Year) pages. https://doi.org/..."""
    if "manual" in r:
        return fix_text(r["manual"])
    au = []
    for given, fam in r["authors"]:
        ini = " ".join(f"{x[0]}." for x in re.split(r"[\s]+", given.replace("-", " -").strip()) if x and x[0].isalpha())
        au.append(f"{ini} {fix_text(fam)}".strip())
    if len(au) > 10:
        au = au[:10] + ["et al."]
    a = ", ".join(au)
    title = fix_text(r["title"]).rstrip(".")
    jn = fix_text(r.get("journal") or r.get("short") or "")
    vol = r.get("volume") or ""
    pg = r.get("page") or (r.get("article_number") or "")
    pg = str(pg).replace("-", "\u2013")
    if r["type"] == "proceedings-article":
        s = f"{a}, {title}, in: {jn}, {r['year']}"
        if pg:
            s += f", pp. {pg}"
    else:
        s = f"{a}, {title}, {jn}"
        if vol:
            s += f" {vol}"
        s += f" ({r['year']})"
        if pg:
            s += f" {pg}"
    return s + f". https://doi.org/{r['doi']}."


# journal titles abbreviated per the ISSN List of Title Word Abbreviations (LTWA), as the Guide for Authors asks
LTWA = {
    "Applied Energy": "Appl. Energy",
    "Electric Power Systems Research": "Electr. Power Syst. Res.",
    "Energy and Buildings": "Energy Build.",
    "Energy Economics": "Energy Econ.",
    "Sustainable Energy, Grids and Networks": "Sustain. Energy Grids Netw.",
    "IEEE Transactions on Power Delivery": "IEEE Trans. Power Deliv.",
    "IEEE Transactions on Power Systems": "IEEE Trans. Power Syst.",
    "IEEE Transactions on Smart Grid": "IEEE Trans. Smart Grid",
    "International Journal of Electrical Power & Energy Systems": "Int. J. Electr. Power Energy Syst.",
    "International Journal of Electrical Power and Energy Systems": "Int. J. Electr. Power Energy Syst.",
    "International Journal of Sustainable Energy": "Int. J. Sustain. Energy",
    "Journal of Cleaner Production": "J. Clean. Prod.",
    "Journal of Energy Storage": "J. Energy Storage",
    "Journal of Open Source Software": "J. Open Source Softw.",
    "Journal of Renewable and Sustainable Energy": "J. Renew. Sustain. Energy",
    "Mathematical Programming Computation": "Math. Program. Comput.",
    "Operations Research": "Oper. Res.",
    "Renewable and Sustainable Energy Reviews": "Renew. Sustain. Energy Rev.",
    "Renewable Energy": "Renew. Energy",
    "Scientific Data": "Sci. Data",
    "Solar Energy": "Sol. Energy",
    "The Annals of Statistics": "Ann. Stat.",
    "Annals of Statistics": "Ann. Stat.",
    "Official Journal of the European Union": "Off. J. Eur. Union",
}


def ltwa(s):
    for full, ab in sorted(LTWA.items(), key=lambda kv: -len(kv[0])):
        s = re.sub(r"(, )" + re.escape(full) + r"(?= (?:L )?\d)", lambda m: m.group(1) + ab, s)
    return s


class Citer:
    def __init__(self, refs):
        self.refs = refs
        self.order = []

    def __call__(self, *keys):
        nums = []
        for k in keys:
            if k not in self.refs:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        nums = sorted(set(nums))
        # compress runs: [1-3,5]
        out, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            out.append(f"{nums[i]}\u2013{nums[j]}" if j - i >= 2 else ", ".join(str(n) for n in nums[i:j + 1]))
            i = j + 1
        return "[" + ", ".join(out) + "]"

    def write(self, doc):
        for n, k in enumerate(self.order, 1):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.9)
            p.paragraph_format.space_after = Pt(3)
            # Elsevier: "[dataset]" immediately before a data reference (removed at typesetting)
            tag = "[dataset] " if k in getattr(self, "datasets", ()) else ""
            r = p.add_run(f"[{n}]\t{tag}{ltwa(format_ref(self.refs[k]))}")
            r.font.size = Pt(11)
        unused = [k for k in self.refs if k not in self.order]
        return unused
