#!/usr/bin/env python3
"""Shared layout helpers for the SkyEye report."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "report" / "assets"
OUT = ROOT / "docs" / "SkyEye_Report.docx"

NAVY = "0F172A"
SLATE = "334155"
MUTED = "64748B"
BLUE = "1D4ED8"
BLUE_LIGHT = "DBEAFE"
BLUE_PALE = "EFF6FF"
AMBER = "B45309"
AMBER_PALE = "FFFBEB"
GREEN = "15803D"
GREEN_PALE = "F0FDF4"
LINE = "CBD5E1"
LINE_LIGHT = "E2E8F0"
PAPER = "F8FAFC"
WHITE = "FFFFFF"
FONT = "Liberation Sans"
MONO = "Liberation Mono"
CONTENT_WIDTH = 7.0

RICH = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_run_font(run, name: str = FONT) -> None:
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:eastAsia"), name)
    rpr.rFonts.set(qn("w:cs"), name)


def set_run_shading(run, fill: str) -> None:
    rpr = run._element.get_or_add_rPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    rpr.append(shd)


def letter_space(run, twips: int = 24) -> None:
    rpr = run._element.get_or_add_rPr()
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:val"), str(twips))
    rpr.append(spacing)


def preserve_space(run) -> None:
    for node in run._r.findall(qn("w:t")):
        node.set(qn("xml:space"), "preserve")


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def cell_margins(cell, top=0.05, start=0.07, bottom=0.05, end=0.07) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for side, inches in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(int(inches * 1440)))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


def cell_border(cell, edge: str, color: str, size: int = 8, space: int = 0) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    node = OxmlElement(f"w:{edge}")
    node.set(qn("w:val"), "single")
    node.set(qn("w:sz"), str(size))
    node.set(qn("w:space"), str(space))
    node.set(qn("w:color"), color)
    borders.append(node)


def table_borders(table, top=LINE, bottom=LINE, inside=LINE_LIGHT, vertical=None) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    spec = {
        "top": (top, 6),
        "left": (None, 0),
        "bottom": (bottom, 6),
        "right": (None, 0),
        "insideH": (inside, 4),
        "insideV": (vertical, 4),
    }
    for edge, (color, size) in spec.items():
        node = OxmlElement(f"w:{edge}")
        if color is None:
            node.set(qn("w:val"), "nil")
        else:
            node.set(qn("w:val"), "single")
            node.set(qn("w:sz"), str(size))
            node.set(qn("w:space"), "0")
            node.set(qn("w:color"), color)
        borders.append(node)
    tbl_pr.append(borders)


def no_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "nil")
        borders.append(node)
    tbl_pr.append(borders)


def table_width(table, width: float = CONTENT_WIDTH) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(int(width * 1440)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)


def row_height(row, inches: float, exact: bool = False) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    height = OxmlElement("w:trHeight")
    height.set(qn("w:val"), str(int(inches * 1440)))
    height.set(qn("w:hRule"), "exact" if exact else "atLeast")
    tr_pr.append(height)


def cant_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:cantSplit")
    tr_pr.append(node)


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:tblHeader")
    tr_pr.append(node)


def paragraph_border(paragraph, edge: str, color: str, size: int = 6, space: int = 2) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = p_pr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        p_pr.append(borders)
    node = OxmlElement(f"w:{edge}")
    node.set(qn("w:val"), "single")
    node.set(qn("w:sz"), str(size))
    node.set(qn("w:space"), str(space))
    node.set(qn("w:color"), color)
    borders.append(node)


def add_rich(paragraph, text: str, size: float = 9.4, color: str = SLATE, bold: bool = False) -> None:
    for part in RICH.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
            run.font.size = Pt(size)
            run.font.color.rgb = rgb(NAVY)
            set_run_font(run)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.size = Pt(size - 0.35)
            run.font.color.rgb = rgb(NAVY)
            set_run_font(run, MONO)
            set_run_shading(run, "F1F5F9")
        else:
            run = paragraph.add_run(part)
            run.bold = bold
            run.font.size = Pt(size)
            run.font.color.rgb = rgb(color)
            set_run_font(run)


def spacer(doc, pts: float = 4) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(max(1, pts))
    run = p.add_run("")
    run.font.size = Pt(1)


def h1(doc, number: str, kicker: str, title: str, break_before: bool = False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    if break_before:
        p.paragraph_format.page_break_before = True
    if not break_before:
        p.paragraph_format.space_before = Pt(10)
    run = p.add_run(f"{number}  /  {kicker.upper()}")
    run.bold = True
    run.font.size = Pt(7.0)
    run.font.color.rgb = rgb(BLUE)
    set_run_font(run)
    letter_space(run, 28)

    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(7)
    title_p.paragraph_format.keep_with_next = True
    run = title_p.add_run(title)
    run.bold = True
    run.font.size = Pt(17.5)
    run.font.color.rgb = rgb(NAVY)
    set_run_font(run)
    paragraph_border(title_p, "bottom", LINE, 6, 4)
    return title_p


def h2(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(10.8)
    run.font.color.rgb = rgb(BLUE)
    set_run_font(run)
    return p


def h3(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(9.6)
    run.font.color.rgb = rgb(NAVY)
    set_run_font(run)
    return p


def body(doc, text: str, size: float = 9.4, color: str = SLATE, after: float = 4.5, before: float = 0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.22
    p.paragraph_format.widow_control = True
    add_rich(p, text, size=size, color=color)
    return p


def lead(doc, text: str):
    return body(doc, text, size=10.1, color="1E293B", after=6)


def bullet(doc, text: str, size: float = 9.2):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.first_line_indent = Inches(-0.14)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.2)
    p.paragraph_format.line_spacing = 1.18
    run = p.add_run("•  ")
    run.bold = True
    run.font.size = Pt(size)
    run.font.color.rgb = rgb(BLUE)
    set_run_font(run)
    add_rich(p, text, size=size)
    return p


def numbered(doc, number: int, text: str, size: float = 9.2):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.27)
    p.paragraph_format.first_line_indent = Inches(-0.22)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.6)
    p.paragraph_format.line_spacing = 1.18
    run = p.add_run(f"{number}.")
    run.bold = True
    run.font.size = Pt(size)
    run.font.color.rgb = rgb(BLUE)
    set_run_font(run)
    run = p.add_run("  ")
    run.font.size = Pt(size)
    set_run_font(run)
    add_rich(p, text, size=size)
    return p


def callout(doc, label: str, text: str, fill: str = BLUE_PALE, edge: str = BLUE, after: float = 6):
    table = doc.add_table(rows=1, cols=1)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_width(table)
    no_borders(table)
    row = table.rows[0]
    cant_split(row)
    cell = row.cells[0]
    cell.width = Inches(CONTENT_WIDTH)
    shade_cell(cell, fill)
    cell_border(cell, "left", edge, 24)
    cell_margins(cell, 0.09, 0.14, 0.09, 0.14)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run(label.upper())
    run.bold = True
    run.font.size = Pt(6.8)
    run.font.color.rgb = rgb(edge)
    set_run_font(run)
    letter_space(run, 22)

    p2 = cell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    p2.paragraph_format.line_spacing = 1.2
    add_rich(p2, text, size=8.9)
    spacer(doc, after)


def code_block(doc, lines: list[str], size: float = 7.2, after: float = 6):
    table = doc.add_table(rows=1, cols=1)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_width(table)
    no_borders(table)
    row = table.rows[0]
    cant_split(row)
    cell = row.cells[0]
    cell.width = Inches(CONTENT_WIDTH)
    shade_cell(cell, PAPER)
    cell_border(cell, "left", BLUE, 20)
    cell_border(cell, "top", LINE_LIGHT, 4)
    cell_border(cell, "bottom", LINE_LIGHT, 4)
    cell_border(cell, "right", LINE_LIGHT, 4)
    cell_margins(cell, 0.08, 0.12, 0.08, 0.12)

    for index, line in enumerate(lines):
        p = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.04
        run = p.add_run(line if line else " ")
        run.font.size = Pt(size)
        run.font.color.rgb = rgb(NAVY)
        set_run_font(run, MONO)
        preserve_space(run)
    spacer(doc, after)


def table_caption(doc, number: int, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(f"Table {number}. ")
    run.bold = True
    run.font.size = Pt(7.8)
    run.font.color.rgb = rgb(BLUE)
    set_run_font(run)
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(7.8)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)


def table(
    doc,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    caption: str | None = None,
    number: int | None = None,
    font_size: float = 7.9,
    header_size: float = 7.3,
    first_col_bold: bool = False,
    aligns: list[int] | None = None,
    zebra: bool = True,
):
    if caption and number:
        table_caption(doc, number, caption)

    table_obj = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table_obj.autofit = False
    table_obj.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_width(table_obj)
    table_borders(table_obj)
    for index, width in enumerate(widths):
        table_obj.columns[index].width = Inches(width)

    header_row = table_obj.rows[0]
    cant_split(header_row)
    repeat_header(header_row)
    row_height(header_row, 0.24)
    for index, text in enumerate(headers):
        cell = header_row.cells[index]
        cell.width = Inches(widths[index])
        shade_cell(cell, NAVY)
        cell_margins(cell, 0.055, 0.065, 0.055, 0.065)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.alignment = aligns[index] if aligns else WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(header_size)
        run.font.color.rgb = rgb(WHITE)
        set_run_font(run)

    for r_index, row in enumerate(rows):
        table_row = table_obj.rows[r_index + 1]
        cant_split(table_row)
        for c_index, text in enumerate(row):
            cell = table_row.cells[c_index]
            cell.width = Inches(widths[c_index])
            if zebra and r_index % 2 == 1:
                shade_cell(cell, PAPER)
            cell_margins(cell, 0.05, 0.065, 0.05, 0.065)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            p.alignment = aligns[c_index] if aligns else WD_ALIGN_PARAGRAPH.LEFT
            add_rich(
                p,
                text,
                size=font_size,
                color=NAVY if (first_col_bold and c_index == 0) else SLATE,
                bold=first_col_bold and c_index == 0,
            )
    for row in table_obj.rows[:-1]:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
    spacer(doc, 4)


def figure(doc, filename: str, width: float, number: int, caption: str):
    path = ASSETS / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(7)
    cap.paragraph_format.keep_together = True
    run = cap.add_run(f"Figure {number}. ")
    run.bold = True
    run.font.size = Pt(7.8)
    run.font.color.rgb = rgb(BLUE)
    set_run_font(run)
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(7.8)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)


def add_field(paragraph, instruction: str, size: float = 7.2) -> None:
    run = paragraph.add_run()
    run.font.size = Pt(size)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(sep)
    run._r.append(text)
    run._r.append(end)


def configure_header_footer(doc: Document) -> None:
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    section.header_distance = Inches(0.33)
    section.footer_distance = Inches(0.3)

    header = section.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(CONTENT_WIDTH), WD_ALIGN_PARAGRAPH.RIGHT)
    run = p.add_run("SKYEYE")
    run.bold = True
    run.font.size = Pt(7.0)
    run.font.color.rgb = rgb(NAVY)
    set_run_font(run)
    run = p.add_run("   ·   TECHNICAL REPORT")
    run.font.size = Pt(6.8)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)
    run = p.add_run("\tFLYTBASE AI ENGINEER ASSIGNMENT")
    run.font.size = Pt(6.6)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)
    paragraph_border(p, "bottom", LINE_LIGHT, 4, 2)

    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(CONTENT_WIDTH), WD_ALIGN_PARAGRAPH.RIGHT)
    run = p.add_run("Dinesh Thumma   ·   December 2026")
    run.font.size = Pt(6.8)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)
    run = p.add_run("\tPAGE ")
    run.font.size = Pt(6.8)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)
    add_field(p, "PAGE")
    run = p.add_run(" / ")
    run.font.size = Pt(6.8)
    run.font.color.rgb = rgb(MUTED)
    set_run_font(run)
    add_field(p, "NUMPAGES")
    paragraph_border(p, "top", LINE_LIGHT, 4, 3)

    for first in (section.first_page_header, section.first_page_footer):
        for paragraph in first.paragraphs:
            paragraph.text = ""


def new_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.7)

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(9.4)
    normal.font.color.rgb = rgb(SLATE)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.22
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

    doc.core_properties.title = "SkyEye — A Drone Security Analyst Agent"
    doc.core_properties.author = "Dinesh Thumma"
    doc.core_properties.subject = "FlytBase AI Engineer Assignment — Technical Report"
    doc.core_properties.keywords = (
        "SkyEye, drone security, video RAG, LangChain, SQLite, FTS5, R*Tree, "
        "Florence-2, YOLOv8, FastAPI"
    )
    doc.core_properties.comments = "Two-stage video intelligence: ingest once, store everything, query many times."

    configure_header_footer(doc)
    return doc
