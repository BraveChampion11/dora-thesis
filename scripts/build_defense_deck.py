#!/usr/bin/env python3
"""
Generate the MS AI Thesis Defense presentation (thesis/DORA_Thesis_Defense.pptx)
using python-pptx directly from the user's MS Thesis II template.

All metrics, confidence intervals, latencies, VRAM figures, and counts are
sourced strictly from verified repository logs and thesis LaTeX chapters.
"""

from __future__ import annotations

import pathlib
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE_PPTX = pathlib.Path(
    "/home/i247616/.gemini/antigravity/brain/e76d674a-e49e-4499-807f-bc1208ecf394"
    "/.user_uploaded/media_1798113413400_84ea2d7b.pptx"
)
OUT_PPTX = REPO / "thesis" / "DORA_Thesis_Defense.pptx"

APPROVED_TITLE = (
    "Personal Productivity Assistants: Evaluating Discriminative versus "
    "Generative Routing for Local Small Language Models"
)

# Palette aligned with the template's Office theme + white/black high contrast
C_BLACK = RGBColor(0x00, 0x00, 0x00)
C_DARK = RGBColor(0x1F, 0x29, 0x37)
C_MUTED = RGBColor(0x4B, 0x55, 0x63)
C_SLATE = RGBColor(0x44, 0x54, 0x6A)
C_BLUE = RGBColor(0x44, 0x72, 0xC4)
C_GREEN = RGBColor(0x54, 0x82, 0x35)
C_ORANGE = RGBColor(0xC5, 0x5A, 0x11)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)

BG_CARD = RGBColor(0xF7, 0xF8, 0xFA)
BG_BLUE = RGBColor(0xEE, 0xF4, 0xFB)
BG_GREEN = RGBColor(0xEF, 0xF6, 0xEB)
BG_ORANGE = RGBColor(0xFD, 0xF2, 0xEA)
BG_ALT = RGBColor(0xF8, 0xFA, 0xFC)
BG_HILITE = RGBColor(0xE6, 0xF0, 0xFA)

FONT_NAME = "Arial"
TOTAL_SLIDES = 15


def set_cell_border(cell, color_hex: str = "CBD5E1", sz_emu: int = 6350) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
        ln = parse_xml(
            f'<{tag} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'w="{sz_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill></{tag}>'
        )
        tcPr.append(ln)


def set_bullet_on_para(para, char: str = "•") -> None:
    pPr = para._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.22))))
    pPr.set("indent", str(-int(Inches(0.16))))
    for child_tag in ("a:buNone", "a:buChar", "a:buFont"):
        old = pPr.find(qn(child_tag))
        if old is not None:
            pPr.remove(old)
    pPr.append(parse_xml(f'<a:buFont xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" typeface="{FONT_NAME}"/>'))
    pPr.append(parse_xml(f'<a:buChar xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" char="{char}"/>'))


def remove_shape(shape) -> None:
    el = shape._element
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def prepare_content_slide(slide, title_text: str, slide_num: int, notes_text: str) -> None:
    # Remove any non-title content placeholders inherited from slideLayout2
    for sh in list(slide.shapes):
        if sh.is_placeholder and sh.placeholder_format.idx != 0:
            remove_shape(sh)

    title_sh = slide.shapes.title
    title_sh.left = Inches(0.50)
    title_sh.top = Inches(0.14)
    title_sh.width = Inches(12.33)
    title_sh.height = Inches(0.86)
    tf = title_sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title_text
    r.font.name = FONT_NAME
    r.font.size = Pt(25)
    r.font.bold = True
    r.font.color.rgb = C_BLACK

    # Subtle rule under title
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(1.02), Inches(12.33), Inches(0.025))
    rule.fill.solid()
    rule.fill.fore_color.rgb = C_SLATE
    rule.line.fill.background()

    # Footer strip matching approved title identically + slide number
    ftr_box = slide.shapes.add_textbox(Inches(0.50), Inches(7.05), Inches(11.10), Inches(0.32))
    ftf = ftr_box.text_frame
    ftf.word_wrap = False
    ftf.margin_left = ftf.margin_right = ftf.margin_top = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fp.alignment = PP_ALIGN.LEFT
    fr = fp.add_run()
    fr.text = f"{APPROVED_TITLE}  |  December 2026"
    fr.font.name = FONT_NAME
    fr.font.size = Pt(8.5)
    fr.font.color.rgb = C_MUTED

    num_box = slide.shapes.add_textbox(Inches(11.65), Inches(7.05), Inches(1.18), Inches(0.32))
    ntf = num_box.text_frame
    ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
    np = ntf.paragraphs[0]
    np.alignment = PP_ALIGN.RIGHT
    nr = np.add_run()
    nr.text = f"{slide_num} / {TOTAL_SLIDES}"
    nr.font.name = FONT_NAME
    nr.font.size = Pt(9)
    nr.font.bold = True
    nr.font.color.rgb = C_SLATE

    # Presenter notes
    notes_slide = slide.notes_slide
    notes_tf = notes_slide.notes_text_frame
    notes_tf.text = notes_text


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    heading: str,
    bullets: list[tuple[str, str] | str],
    fill_rgb: RGBColor = BG_CARD,
    accent_rgb: RGBColor = C_SLATE,
    head_pt: float = 14.0,
    body_pt: float = 12.0,
    space_after_pt: float = 4.0,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(0.75)

    # Left accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.065), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_rgb
    bar.line.fill.background()

    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.10)
    tf.margin_bottom = Inches(0.08)

    hp = tf.paragraphs[0]
    hp.space_before = Pt(0)
    hp.space_after = Pt(5)
    hr = hp.add_run()
    hr.text = heading
    hr.font.name = FONT_NAME
    hr.font.size = Pt(head_pt)
    hr.font.bold = True
    hr.font.color.rgb = accent_rgb

    for item in bullets:
        bp = tf.add_paragraph()
        bp.space_before = Pt(1.5)
        bp.space_after = Pt(space_after_pt)
        set_bullet_on_para(bp)
        if isinstance(item, tuple):
            lead, rest = item
            r1 = bp.add_run()
            r1.text = lead
            r1.font.name = FONT_NAME
            r1.font.size = Pt(body_pt)
            r1.font.bold = True
            r1.font.color.rgb = C_BLACK
            r2 = bp.add_run()
            r2.text = rest
            r2.font.name = FONT_NAME
            r2.font.size = Pt(body_pt)
            r2.font.color.rgb = C_DARK
        else:
            r1 = bp.add_run()
            r1.text = item
            r1.font.name = FONT_NAME
            r1.font.size = Pt(body_pt)
            r1.font.color.rgb = C_DARK


def add_banner(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lead: str,
    body: str,
    fill_rgb: RGBColor = BG_CARD,
    accent_rgb: RGBColor = C_SLATE,
    pt: float = 12.5,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(0.75)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.065), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_rgb
    bar.line.fill.background()

    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)

    p = tf.paragraphs[0]
    r1 = p.add_run()
    r1.text = lead
    r1.font.name = FONT_NAME
    r1.font.size = Pt(pt)
    r1.font.bold = True
    r1.font.color.rgb = accent_rgb
    r2 = p.add_run()
    r2.text = body
    r2.font.name = FONT_NAME
    r2.font.size = Pt(pt)
    r2.font.color.rgb = C_DARK


def add_picture_fitted(
    slide,
    img_path: pathlib.Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    border: bool = True,
) -> None:
    pw, ph = Image.open(img_path).size
    aspect = pw / ph
    w = max_w
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    dx = (max_w - w) / 2.0
    dy = (max_h - h) / 2.0
    pic = slide.shapes.add_picture(str(img_path), Inches(x + dx), Inches(y + dy), Inches(w), Inches(h))
    if border:
        pic.line.color.rgb = C_BORDER
        pic.line.width = Pt(0.75)


def add_styled_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    col_widths: list[float],
    headers: list[str],
    rows: list[list[tuple[str, bool] | tuple[str, bool, RGBColor] | str]],
    hdr_pt: float = 10.5,
    body_pt: float = 10.0,
    aligns: list[PP_ALIGN] | None = None,
    highlight_rows: set[int] | None = None,
    row_heights: list[float] | None = None,
) -> None:
    assert abs(sum(col_widths) - w) < 0.03, f"widths sum {sum(col_widths)} != {w}"
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    tbl.first_row = True
    tbl.horz_banding = False
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    if aligns is None:
        aligns = [PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * (len(headers) - 1)
    highlight_rows = highlight_rows or set()

    if row_heights is not None:
        for ri, rh in enumerate(row_heights):
            tbl.rows[ri].height = Inches(rh)

    # Header row
    for ci, h_txt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_SLATE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        set_cell_border(cell)
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[ci]
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_NAME
        r.font.size = Pt(hdr_pt)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Body rows
    for ri, row in enumerate(rows):
        is_hi = ri in highlight_rows
        bg = BG_HILITE if is_hi else (BG_ALT if ri % 2 == 1 else C_WHITE)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.035)
            cell.margin_bottom = Inches(0.035)
            set_cell_border(cell, "94A3B8" if is_hi else "CBD5E1")
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[ci]
            r = p.add_run()
            if isinstance(val, tuple) and len(val) == 3:
                txt, is_b, fg = val
            elif isinstance(val, tuple):
                txt, is_b = val
                fg = C_BLACK if (is_b or is_hi) else C_DARK
            else:
                txt, is_b = val, False
                fg = C_BLACK if is_hi else C_DARK
            r.text = txt
            r.font.name = FONT_NAME
            r.font.size = Pt(body_pt)
            r.font.bold = is_b or is_hi
            r.font.color.rgb = fg


def build_presentation() -> None:
    prs = Presentation(str(TEMPLATE_PPTX))
    prs.core_properties.title = APPROVED_TITLE
    prs.core_properties.author = "Tehami Azmat (24i-7616)"
    prs.core_properties.subject = "MS Artificial Intelligence Thesis Defense — FAST-NUCES Islamabad"

    # Ensure we have exactly 15 slides (reuse existing 6 template slides, add 9 via Title Only layout)
    title_only_layout = prs.slide_layouts[5]
    while len(prs.slides) < TOTAL_SLIDES:
        prs.slides.add_slide(title_only_layout)

    # ------------------------------------------------------------------
    # SLIDE 1: Title Slide (reuse slide 1 layout 0: Title Slide)
    # ------------------------------------------------------------------
    s1 = prs.slides[0]
    t1 = s1.shapes.title
    t1.left = Inches(0.75)
    t1.top = Inches(1.15)
    t1.width = Inches(11.83)
    t1.height = Inches(2.15)
    t1_tf = t1.text_frame
    t1_tf.clear()
    t1_tf.word_wrap = True
    t1_tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    tp = t1_tf.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    tr = tp.add_run()
    tr.text = APPROVED_TITLE
    tr.font.name = FONT_NAME
    tr.font.size = Pt(31)
    tr.font.bold = True
    tr.font.color.rgb = C_BLACK

    sub1 = s1.placeholders[1]
    sub1.left = Inches(0.85)
    sub1.top = Inches(3.55)
    sub1.width = Inches(11.63)
    sub1.height = Inches(2.85)
    stf = sub1.text_frame
    stf.clear()
    stf.word_wrap = True
    lines = [
        ("MS Artificial Intelligence Thesis Defense", 20, True, C_SLATE, 10),
        ("Evaluated System: DORA (Modular Four-Component Local Pipeline)", 14, False, C_MUTED, 12),
        ("Candidate: Tehami Azmat (24i-7616)   |   Supervisor: Dr. Mehreen Alam", 16, True, C_DARK, 6),
        ("Examiners: Dr. Labiba Fahad & Ms. Maryam Shahbaz", 14, False, C_MUTED, 10),
        ("FAST School of Computing, FAST-NUCES, Islamabad  •  December 2026", 15, True, C_BLUE, 0),
    ]
    for idx, (txt, sz, bld, col, aft) in enumerate(lines):
        p = stf.paragraphs[0] if idx == 0 else stf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(2)
        p.space_after = Pt(aft)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT_NAME
        r.font.size = Pt(sz)
        r.font.bold = bld
        r.font.color.rgb = col

    s1.notes_slide.notes_text_frame.text = (
        f"Welcome Dr. Mehreen Alam and examiners. Today I am presenting my MS Artificial Intelligence thesis: "
        f"'{APPROVED_TITLE}', implemented and evaluated through the DORA modular four-component local pipeline. "
        "Before reviewing the research methodology and results, Slide 2 summarizes the exact revisions completed "
        "to address previous examination feedback on terminology, diagrams, hardware transparency, baselines, and limitations."
    )

    # ------------------------------------------------------------------
    # SLIDE 2: Summary of Revisions
    # ------------------------------------------------------------------
    s2 = prs.slides[1]
    prepare_content_slide(
        s2,
        "Summary of Revisions",
        2,
        (
            "This slide directly addresses every point raised during earlier thesis review. Every listed revision "
            "exists in the current thesis LaTeX chapters and evaluation artifacts: Ch. 2 Section 2.1 defines AI, "
            "AI agents, and agentic AI; Ch. 1 and Ch. 3 frame DORA as a deterministic four-component pipeline rather "
            "than four autonomous agents; all diagrams were verified against dora/pipeline.py, router/, and manifests; "
            "exact hardware and VRAM specs (RTX 4000 Ada, 6.034-6.325 GB) are reported; frozen val/test separation "
            "and controlled comparisons against generative and single-agent baselines are included; and all scope "
            "limitations (in-memory simulation, partial human review, post-inspection threshold rule, float16 GPU) "
            "are stated explicitly."
        ),
    )
    add_styled_table(
        s2,
        0.50,
        1.22,
        12.33,
        5.58,
        [3.35, 8.98],
        ["Previous Concern", "Revision Made (Verified in Thesis & Deck)"],
        [
            [
                ("Terminology & System Identity", True),
                "Clarified AI, AI agents, and agentic AI (Ch. 2, Sec. 2.1); reframed DORA as a modular sequential four-component pipeline rather than four autonomous agents (Ch. 1 & Ch. 3).",
            ],
            [
                ("Architecture Diagrams", True),
                "Replaced generic schematics with code-verified Draw.io diagrams (01-06) audited against dora/pipeline.py, router/semantic_router*.py, and benchmark manifests.",
            ],
            [
                ("Technical Specifications", True),
                "Reported exact parameter counts (all-MiniLM-L6-v2 22M; Qwen2.5-3B-Instruct 3B), disk sizes (87.34 MiB / 5.76 GiB / 114.25 MiB), RTX 4000 Ada GPU specs, and measured VRAM (6.034-6.325 GB).",
            ],
            [
                ("Experimental Methodology", True),
                "Documented 543 -> 497 leakage screening, strict val/test freeze, two-pass LLM + blinded author-review protocol, and unified_v2 strict validation definitions.",
            ],
            [
                ("Baseline Comparisons", True),
                "Added controlled evaluations comparing discriminative routing (v1 @ 0.30, v2 @ 0.40), zero-shot generative routing (Qwen2.5-3B), and all-25-tools single-agent execution.",
            ],
            [
                ("Limitations & Scope", True),
                "Explicitly disclosed in-memory SimulatedToolRuntime (deferred FastAPI/SQLite), 130/497 human review & v5 ID exposure, post-inspection Macro-F1 criterion, and desktop float16 GPU bounds.",
            ],
        ],
        hdr_pt=12.0,
        body_pt=11.0,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )

    # ------------------------------------------------------------------
    # SLIDE 3: Motivation & Problem Statement (Literature-grounded ONLY)
    # ------------------------------------------------------------------
    s3 = prs.slides[2]
    prepare_content_slide(
        s3,
        "Motivation & Problem Statement",
        3,
        (
            "Note that this slide motivates the problem strictly from established literature without mixing in our "
            "own experimental results (which appear on Slides 8-11). First, cloud-hosted assistants transmit private "
            "calendars, reminders, notes, and files externally, exposing user data outside local control (Shakeel et al., "
            "2025). Second, while position studies suggest small LMs under 10B parameters fit narrow, structured tasks "
            "(Belcak et al., 2025), empirical evaluations show small models remain brittle in instruction following, "
            "prompt formatting, and multi-step tool invocation (Kavathekar et al., 2025). Third, generative routing "
            "invokes autoregressive token decoding just to decide the control path, adding inference latency before "
            "execution. Therefore, we investigate discriminative versus generative routing for local productivity automation."
        ),
    )
    add_card(
        s3,
        0.50,
        1.25,
        5.98,
        2.55,
        "1. Cloud Exposure & Privacy Motivation",
        [
            ("External data transmission: ", "Cloud assistants send calendars, reminders, notes, tasks, and files to remote servers."),
            ("Empirical leakage risk: ", "Prior audits document sensitive-information disclosure in cloud chatbot prompts (Shakeel et al., 2025)."),
            ("Scoped local benefit: ", "On-device execution avoids external network transmission of user text during inference."),
        ],
        fill_rgb=BG_ORANGE,
        accent_rgb=C_ORANGE,
        head_pt=14.5,
        body_pt=12.0,
    )
    add_card(
        s3,
        6.85,
        1.25,
        5.98,
        2.55,
        "2. Small Language Model Tool-Use Limits",
        [
            ("Narrow-task suitability: ", "Models below ~10B parameters suit repetitive schema-bound automation (Belcak et al., 2025)."),
            ("Execution brittleness: ", "Small LMs exhibit sensitivity to prompt formatting, abstention, and multi-step tool use (Kavathekar et al., 2025)."),
            ("Safety asymmetry: ", "Unwanted tool execution on personal records is costlier than asking for clarification."),
        ],
        fill_rgb=BG_BLUE,
        accent_rgb=C_BLUE,
        head_pt=14.5,
        body_pt=12.0,
    )
    add_card(
        s3,
        0.50,
        4.00,
        5.98,
        2.80,
        "3. Generative Routing Overhead",
        [
            ("Autoregressive control cost: ", "Using a generative LLM to classify intent requires full token decoding prior to tool execution."),
            ("Resource contention: ", "Prompted routing competes with downstream generation for local GPU memory and compute."),
            ("Opaque failure paths: ", "Single-pass generative prompts mix intent gating, splitting, and argument extraction."),
        ],
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        head_pt=14.5,
        body_pt=12.0,
    )
    add_card(
        s3,
        6.85,
        4.00,
        5.98,
        2.80,
        "4. Core Research Problem",
        [
            ("Discriminative vs. generative control: ", "Investigate whether lightweight embedding routing outperforms generative routing in local productivity automation."),
            ("Tri-route gating: ", "Separate single-tool (DIRECT), abstain/clarify (CONDITIONAL), and compound (DECOMPOSE) paths deterministically."),
            ("Controlled fairness: ", "Compare orchestrators while holding tool schemas, fine-tuned executor, and hardware identical."),
        ],
        fill_rgb=BG_GREEN,
        accent_rgb=C_GREEN,
        head_pt=14.5,
        body_pt=12.0,
    )

    # ------------------------------------------------------------------
    # SLIDE 4: Research Gap, Aim & Research Questions
    # ------------------------------------------------------------------
    s4 = prs.slides[3]
    prepare_content_slide(
        s4,
        "Research Gap, Aim & Research Questions",
        4,
        (
            "Existing routing papers such as FrugalGPT and RouteLLM route across cloud APIs by price, while PEARL "
            "evaluates learned routing in RAG and TinyAgent uses a single SLM with tool retrieval without comparing "
            "discriminative vs. generative orchestration or measuring false abstentions alongside inappropriate executions. "
            "DORA contributes a controlled empirical evaluation fixing the 25 productivity tool schemas, Epoch-1 QLoRA "
            "Qwen2.5-3B-Instruct executor, deterministic validation/in-memory runtime, and RTX 4000 Ada hardware while "
            "isolating the routing control layer to answer RQ1 through RQ4."
        ),
    )
    add_banner(
        s4,
        0.50,
        1.20,
        12.33,
        0.95,
        "Empirical Gap: ",
        "No prior study holds a 25-tool local productivity stack, fine-tuned 3B executor, and consumer GPU fixed "
        "while isolating discriminative vs. generative routing and measuring false abstention + inappropriate execution jointly.",
        fill_rgb=BG_ORANGE,
        accent_rgb=C_ORANGE,
        pt=12.5,
    )
    add_card(
        s4,
        0.50,
        2.32,
        4.45,
        4.50,
        "Controlled Study Design",
        [
            ("Fixed Executor: ", "Qwen2.5-3B-Instruct + Epoch-1 QLoRA (4-bit NF4 train, float16 eval)."),
            ("Fixed Tool Layer: ", "25 productivity tools across 5 domains + strict schema validator + in-memory simulator."),
            ("Isolated Variable: ", "Swap only router (v1 @ 0.30, v2 @ 0.40, zero-shot Qwen) vs. all-25-tools single-agent."),
            ("Same Hardware: ", "Single RTX 4000 Ada GPU (20,475 MiB VRAM), zero cloud API calls."),
        ],
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        head_pt=14.5,
        body_pt=12.0,
    )
    add_card(
        s4,
        5.15,
        2.32,
        7.68,
        4.50,
        "Research Questions (RQ1-RQ4)",
        [
            ("RQ1 (Routing & Centroid Dilution): ", "How accurately/safely does frozen MiniLM classify clinc150 vs. in-domain cohorts, and do 5 DIRECT sub-centroids mitigate centroid dilution?"),
            ("RQ2 (vs. Generative Router): ", "How does discriminative routing compare with zero-shot Qwen2.5-3B routing in accuracy, OOD refusal, and stage latency?"),
            ("RQ3 (End-to-End Pipeline): ", "With CONDITIONAL short-circuiting and strict schema checks, how does DORA compare with generative-router and single-agent baselines?"),
            ("RQ4 (Deployment Trade-Offs): ", "What false-abstention vs. inappropriate-execution, rule-splitting, and memorization trade-offs govern local use?"),
        ],
        fill_rgb=BG_BLUE,
        accent_rgb=C_BLUE,
        head_pt=14.5,
        body_pt=12.0,
    )

    # ------------------------------------------------------------------
    # SLIDE 5: System Architecture (Diagram Polish)
    # ------------------------------------------------------------------
    s5 = prs.slides[4]
    prepare_content_slide(
        s5,
        "DORA Four-Component System Architecture",
        5,
        (
            "This diagram is verified directly against dora/pipeline.py. DORA consists of four deterministic logical "
            "components—not autonomous agents: (1) Discriminative Semantic Router with an 8-marker conjunctive regex "
            "bypass and frozen all-MiniLM-L6-v2 encoder (22M params, 384-d, 87.34 MiB); (2) Rule-Based Decomposer "
            "split_compound_request() protecting noun phrases like 'research and development'; (3) Generative Function-Call "
            "Executor using Qwen2.5-3B-Instruct (5.76 GiB) + Epoch-1 LoRA (r=16, alpha=32, 4-bit NF4 QLoRA training, "
            "torch.float16 greedy decoding at evaluation); and (4) CONDITIONAL short-circuit gate (0 ms executor), "
            "validate_tool_call(), destructive requires_approval flags, and in-memory SimulatedToolRuntime (25 tools; "
            "FastAPI/SQLite remains deferred future work)."
        ),
    )
    img_arch = REPO / "outputs" / "diagrams" / "slides_01_system_architecture.png"
    add_picture_fitted(s5, img_arch, 0.50, 1.22, 8.20, 5.60, border=True)
    add_card(
        s5,
        8.86,
        1.22,
        3.97,
        5.60,
        "Four Logical Components",
        [
            ("Deterministic Pipeline: ", "Sequential dora/pipeline.py orchestration (not autonomous agents)."),
            ("1. Router: ", "8-marker regex bypass + frozen all-MiniLM-L6-v2 (22M, 384d, 87.34 MiB)."),
            ("2. Decomposer: ", "Rule-based splitter; guards noun-phrase 'and'."),
            ("3. Executor: ", "Qwen2.5-3B + Epoch-1 LoRA (r=16, alpha=32; NF4 train / float16 eval)."),
            ("4. Gate & Runtime: ", "CONDITIONAL short-circuit (0 ms LLM), schema validator, in-memory SimulatedToolRuntime (25 tools; FastAPI/SQLite deferred)."),
        ],
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        head_pt=14.0,
        body_pt=11.5,
    )

    # ------------------------------------------------------------------
    # SLIDE 6: Discriminative Router & Centroid Dilution (Polished Diagram)
    # ------------------------------------------------------------------
    s6 = prs.slides[5]
    prepare_content_slide(
        s6,
        "Discriminative Router & Centroid-Dilution Fix",
        6,
        (
            "Slide 6 shows the internal routing flow in SemanticRouter and ExperimentalSemanticRouter, using the polished "
            "diagram with clear spacing between the 384-d vector arrow and the Cosine Similarity box. Both configurations "
            "use the exact same 59 manually curated anchors (39 DIRECT, 10 CONDITIONAL, 10 DECOMPOSE). Averaging all 39 "
            "DIRECT anchors across five distinct domains pulls the v1 mean centroid toward the semantic origin, causing "
            "35.0% (7/20) false abstention on in-domain validation commands. Partitioning the same 39 anchors into five "
            "domain sub-centroids (Calendar 10, Reminders 6, Tasks 6, Notes 4, Files 13) and taking max cosine similarity "
            "mitigates centroid dilution. Baseline v1 (t=0.30) and Candidate v2 (t=0.40) are evaluated separately—never "
            "combined at runtime—and the four CONDITIONAL taxonomy codes exist only for offline benchmark annotation."
        ),
    )
    img_rtr = REPO / "outputs" / "diagrams" / "slides_02_router_architecture.png"
    add_picture_fitted(s6, img_rtr, 0.50, 1.22, 8.15, 5.60, border=True)
    add_card(
        s6,
        8.80,
        1.22,
        4.03,
        5.60,
        "59 Anchors & Sub-Centroids",
        [
            ("Curated Reference Set: ", "39 DIRECT + 10 CONDITIONAL + 10 DECOMPOSE (identical text across variants)."),
            ("v1 Centroid Dilution (t=0.30): ", "Averaging 39 cross-domain anchors shifts centroid inward -> 35.0% (7/20) val false abstention."),
            ("v2 Sub-Centroids (t=0.40): ", "Same 39 anchors partitioned into 5 domains (10/6/6/4/13) scored via max cosine."),
            ("Strict Isolation: ", "Evaluated separately (never merged); CONDITIONAL subtype codes are offline-only."),
        ],
        fill_rgb=BG_BLUE,
        accent_rgb=C_BLUE,
        head_pt=14.0,
        body_pt=11.5,
    )

    # ------------------------------------------------------------------
    # SLIDE 7: Dataset, Benchmark & Leakage Safeguards
    # ------------------------------------------------------------------
    s7 = prs.slides[6]
    prepare_content_slide(
        s7,
        "Dataset Construction, Tiers & Leakage Safeguards",
        7,
        (
            "All evaluation cohorts remain strictly separated and are never pooled into one accuracy headline. For the "
            "router benchmark (v6-frozen), 543 raw candidates (453 stratified CLINC150+ across 151 intents + 90 authored "
            "in-domain cases) were screened at cosine >= 0.85 using all-MiniLM-L6-v2 against 59 anchors, 616 unique "
            "dora_train texts, and 453 clinc_train references, dropping 46 CLINC near-duplicates and leaving 497 clean "
            "items. Because cosine screening shares the MiniLM backbone, we describe it as a practical heuristic rather "
            "than formal proof of independence. Two-pass local LLM annotation (Phi-3.5-mini + Mistral-7B-v0.3) and blinded "
            "author review verified 130/497 items (90 in-domain: 95.56% agreement vs. authored keys; 40 CLINC spot-check: "
            "97.50% agreement with adjudicated labels). Note that author re-review is blinded self-verification rather "
            "than independent inter-annotator reliability, and v5 class-hint IDs were briefly visible prior to v6 repair."
        ),
    )
    img_bench = REPO / "outputs" / "figures" / "slides_fig7_benchmark_class_distribution.png"
    add_picture_fitted(s7, img_bench, 0.50, 1.22, 6.20, 4.30, border=True)
    add_banner(
        s7,
        0.50,
        5.65,
        6.20,
        1.15,
        "Leakage & Review Caveats: ",
        "543 -> 46 CLINC dropped (cos >= 0.85 heuristic) -> 497 v6. 130/497 blinded author-verified "
        "(not independent IRR); 367 LLM-tier (66 v1 tie-breaks); brief v5 ID exposure prior to v6 repair.",
        fill_rgb=BG_ORANGE,
        accent_rgb=C_ORANGE,
        pt=10.5,
    )
    add_styled_table(
        s7,
        6.88,
        1.22,
        5.95,
        5.58,
        [1.90, 0.72, 3.33],
        ["Dataset / Cohort", "N", "Splits, Tiers & Construction"],
        [
            [("clinc150 (Router)", True), "407", "133 val / 274 test; 40 author-verified, 301 llm_agreed, 66 llm_majority"],
            [("in_domain (Router)", True), "90", "30 val / 60 test; 100% author-verified (incl. 'and' noun-phrase traps)"],
            [("dora_train / val", True), "640/80", "25 schemas; assistant-masked QLoRA training + val checkpoint selection"],
            [("dora_test (Executor)", True), "80", "Paraphrases of 13 scenarios (48 tool, 10 multi, 12 clar, 10 unsup)"],
            [("base_eval_50", True), "50", "40 single-tool (8/domain) + 10 clarification queries"],
            [("generalization_45", True), "45", "Non-templated (15/10/10/10); 0 prefix overlap, cos < 0.85 vs. train"],
        ],
        hdr_pt=10.5,
        body_pt=10.0,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
    )

    # ------------------------------------------------------------------
    # SLIDE 8: Executor Fine-Tuning & Standalone Evaluation
    # ------------------------------------------------------------------
    s8 = prs.slides[7]
    prepare_content_slide(
        s8,
        "Executor QLoRA Fine-Tuning & Standalone Evaluation",
        8,
        (
            "This slide presents standalone executor evaluation (distinct from router evaluation and end-to-end pipeline "
            "evaluation). Qwen2.5-3B-Instruct was trained on dora_train (n=640) for 3 epochs via 4-bit NF4 QLoRA "
            "(rank r=16, alpha=32, lr=1e-4, assistant-only loss masking). Epoch 1 achieved the minimum validation loss "
            "(0.126408 vs. 0.190447 and 0.199075 at Epochs 2-3). Evaluated in torch.float16 under unified_v2, Epoch-1 "
            "LoRA lifted overall strict action accuracy from 68.0% to 80.0% on base_eval_50 and from 70.0% to 87.5% on "
            "dora_test (VRAM 6.034 -> 6.324 GB). Crucially, we preserve the distinction between safe_no_tool (100.0%—no "
            "tool called) and clean_unsupported_refusal (only 20.0% on dora_test, where 8/10 unsupported prompts asked "
            "bogus missing-parameter questions instead of refusing cleanly)."
        ),
    )
    img_loss = REPO / "outputs" / "figures" / "slides_fig1_training_val_loss.png"
    add_picture_fitted(s8, img_loss, 0.50, 1.22, 5.10, 4.10, border=True)
    add_banner(
        s8,
        0.50,
        5.48,
        5.10,
        1.32,
        "Epoch-1 Selection: ",
        "Min val loss 0.1264 at Epoch 1 (train 0.2059); Epochs 2-3 overfit. "
        "4-bit NF4 QLoRA train (r=16, alpha=32); float16 greedy inference (114.25 MiB adapter).",
        fill_rgb=BG_GREEN,
        accent_rgb=C_GREEN,
        pt=11.0,
    )
    add_styled_table(
        s8,
        5.78,
        1.22,
        7.05,
        3.25,
        [1.55, 1.38, 0.72, 0.80, 0.85, 0.90, 0.85],
        ["Dataset", "Model", "Tool%", "Exact%", "Unsup Clean", "Overall Strict", "VRAM (GB)"],
        [
            ["base_eval_50", "Base Qwen", "97.5", "65.0", "---", "68.0", "6.034"],
            ["base_eval_50", "Epoch-1 LoRA", "100.0", "75.0", "---", ("80.0", True), "6.324"],
            ["dora_test (80)", "Base Qwen", "100.0", "75.86", "0.0", "70.0", "6.035"],
            ["dora_test (80)", "Epoch-1 LoRA", "100.0", "96.55", ("20.0", True), ("87.5", True), "6.324"],
        ],
        hdr_pt=9.5,
        body_pt=10.0,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={1, 3},
    )
    add_card(
        s8,
        5.78,
        4.65,
        7.05,
        2.15,
        "Standalone Executor Scope & Refusal Distinction",
        [
            ("dora_test scope (13 scenarios): ", "87.5% strict accuracy reflects template paraphrases, not open generalization."),
            ("safe_no_tool vs. clean refusal: ", "Epoch-1 LoRA achieved 100.0% safe_no_tool on dora_test, yet only 20.0% clean_unsupported_refusal (8/10 asked bogus parameter questions)."),
        ],
        fill_rgb=BG_ORANGE,
        accent_rgb=C_ORANGE,
        head_pt=13.5,
        body_pt=11.5,
    )

    # ------------------------------------------------------------------
    # SLIDE 9: Validation-Only Threshold Selection
    # ------------------------------------------------------------------
    s9 = prs.slides[8]
    prepare_content_slide(
        s9,
        "Validation-Only Threshold & Sub-Centroid Selection",
        9,
        (
            "All router threshold and architecture choices were made strictly on validation splits (clinc150 val n=133, "
            "constructed_in_domain val n=30, dora_synthetic_val n=80) while keeping frozen test splits untouched. "
            "In Step 2, lowering v1_baseline threshold below 0.30 gave no significant Macro-F1 gain on in-domain "
            "(+0.0150 at 0.25, CI [-0.0718, +0.1137]) while significantly degrading clinc150 val (-0.0067, CI [-0.0135, "
            "-0.0013]), so 0.30 was retained. Importantly, we explicitly disclose that the Macro-F1 threshold selection "
            "criterion was adopted after inspecting initial validation sweeps rather than pre-declared beforehand. In the "
            "architecture study, v2_domain_subcentroids at 0.30 tripled CLINC inappropriate execution (4.55% -> 13.64%); "
            "raising v2 to 0.40 bounded CLINC OOD leakage at 6.82% (9/132) while keeping 3x DIRECT recall (0.200 -> 0.600) "
            "and +0.1541* Macro-F1 gain on dora_synthetic_val."
        ),
    )
    img_sweep = REPO / "outputs" / "figures" / "slides_fig3_router_threshold_sweep.png"
    add_picture_fitted(s9, img_sweep, 0.50, 1.18, 12.33, 3.45, border=True)
    add_card(
        s9,
        0.50,
        4.78,
        5.98,
        2.05,
        "Step 2 Retention — v1_baseline (t = 0.30)",
        [
            ("Retention decision: ", "t=0.25 gave +0.0150 In-Dom MF1 (non-sig.) and -0.0067* CLINC val drop -> retained t=0.30."),
            ("Honest methodology note: ", "Macro-F1 selection criterion was adopted after inspecting validation sweeps (not pre-declared)."),
        ],
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        head_pt=13.5,
        body_pt=11.5,
    )
    add_card(
        s9,
        6.85,
        4.78,
        5.98,
        2.05,
        "Validation Selection — v2_domain_subcentroids (t = 0.40)",
        [
            ("OOD safety vs. recall: ", "At t=0.30, CLINC inappropriate execution tripled (4.55% -> 13.64%); t=0.40 kept OOD leakage at 6.82% (9/132)."),
            ("Recall gain: ", "Preserved 3x In-Dom DIRECT recall (0.200 -> 0.600) and +0.1541* on dora_val; test splits stayed frozen."),
        ],
        fill_rgb=BG_BLUE,
        accent_rgb=C_BLUE,
        head_pt=13.5,
        body_pt=11.5,
    )

    # ------------------------------------------------------------------
    # SLIDE 10: Frozen Test Router Results (Simplified Main Summary)
    # ------------------------------------------------------------------
    s10 = prs.slides[9]
    prepare_content_slide(
        s10,
        "Frozen Test Router Results & Latency (Summary)",
        10,
        (
            "For readability, this main slide shows the key frozen router comparison across clinc150 (n=274) and "
            "constructed_in_domain (n=60), with candidate_v2 (0.40) highlighted; the complete table with all baselines "
            "(including linear_head_v1, GPU latencies, 95% CIs, and per-class F1) appears in Appendix A (Slide 14). "
            "Standalone discriminative CPU routing runs at 1.42-2.37 ms mean latency with 0 GB extra GPU VRAM—18.4x-35.7x "
            "faster than zero-shot Qwen2.5-3B GPU routing (70.74-71.09 ms, 5.94 GB VRAM)—while cutting CLINC OOD errors "
            "nearly threefold (26.64% -> 9.49%). However, paired bootstrap Macro-F1 differences between candidate_v2 and "
            "baseline_v1 (+0.0721 on CLINC, -0.0090 on In-Domain) cross zero and are NOT statistically significant, "
            "and standalone keyword_only achieved higher standalone Macro-F1 (0.5583 / 0.6194)."
        ),
    )
    add_styled_table(
        s10,
        0.50,
        1.22,
        12.33,
        4.10,
        [1.90, 2.55, 1.35, 1.35, 1.45, 2.63, 1.10],
        ["Frozen Test Cohort", "Router (Threshold)", "Acc (%)", "Macro-F1", "FA / IE Rate", "Mean Latency", "Extra VRAM"],
        [
            ["clinc150 (n=274)", "baseline_v1 (0.30)", "90.15%", "0.4664", "50.0% / 7.95%", "2.37 ms (CPU)", "0 GB"],
            [("clinc150 (n=274)", True), ("candidate_v2 (0.40)", True), ("90.51%", True), ("0.5385", True), ("30.0% / 8.71%", True), ("2.33 ms (CPU)", True), ("0 GB", True)],
            ["clinc150 (n=274)", "keyword_only (v6)", "93.07%", "0.5583", "---", "0.003 ms (CPU)", "0 GB"],
            ["clinc150 (n=274)", "qwen_zero_shot (v6)", "73.36%", "0.3875", "---", "70.74 ms (GPU)", "5.94 GB"],
            ["in_domain (n=60)", "baseline_v1 (0.30)", "56.67%", ("0.5481", True), "10.0% / 65.0%", "1.44 ms (CPU)", "0 GB"],
            [("in_domain (n=60)", True), ("candidate_v2 (0.40)", True), ("56.67%", True), "0.5391", "10.0% / 75.0%", ("1.42 ms (CPU)", True), ("0 GB", True)],
            ["in_domain (n=60)", "keyword_only (v6)", "63.33%", "0.6194", "---", "0.002 ms (CPU)", "0 GB"],
            ["in_domain (n=60)", "qwen_zero_shot (v6)", "61.67%", "0.5544", "---", "71.09 ms (GPU)", "5.94 GB"],
        ],
        hdr_pt=11.0,
        body_pt=10.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows={1, 5},
    )
    add_card(
        s10,
        0.50,
        5.48,
        6.00,
        1.34,
        "Latency & OOD Efficiency (vs. Zero-Shot Qwen)",
        [
            ("18.4x-35.7x routing speedup: ", "1.42-2.37 ms CPU (0 GB extra VRAM) vs. 70.74-71.09 ms GPU (5.94 GB)."),
            ("OOD guard: ", "Cuts clinc150 errors ~3x (26.64% -> 9.49%)."),
        ],
        fill_rgb=BG_BLUE,
        accent_rgb=C_BLUE,
        head_pt=12.5,
        body_pt=11.0,
        space_after_pt=2.0,
    )
    add_card(
        s10,
        6.83,
        5.48,
        6.00,
        1.34,
        "Statistical Honesty & Appendix Pointer",
        [
            ("Non-significant test MF1 diffs: ", "v2 vs. v1 (+0.0721 CLINC, -0.0090 In-Dom) 95% CIs cross 0; keyword_only led standalone MF1."),
            ("Complete metrics & 95% CIs: ", "See Appendix A (Slide 14) incl. LinearHeadV1."),
        ],
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        head_pt=12.5,
        body_pt=11.0,
        space_after_pt=2.0,
    )

    # ------------------------------------------------------------------
    # SLIDE 11: End-to-End Pipeline Comparison (Simplified Main Summary)
    # ------------------------------------------------------------------
    s11 = prs.slides[10]
    prepare_content_slide(
        s11,
        "End-to-End Pipeline: base_eval_50 & generalization_45 (Summary)",
        11,
        (
            "This slide shows the simplified end-to-end pipeline comparison using SimulatedToolRuntime, highlighting "
            "candidate_v2 (0.40); full metrics (Tool%, Schema%, SimExec%, P95 latency, VRAM) appear in Appendix B "
            "(Slide 15). Note clearly that DORA does NOT universally outperform baselines: on base_eval_50, candidate_v2 "
            "lifts strict action accuracy by +14.00 pp over v1 (60.00% -> 74.00%) by cutting false abstentions from "
            "30.0% to 10.0%, yet still trails generative-router and single-agent baselines (80.00%) by 6.0 pp due to 4 "
            "remaining false abstentions and 1 regex split error (CAL05). On non-templated generalization_45, "
            "candidate_v2 ties lora_single_agent at 80.00% strict accuracy, reaches 100.0% clean_unsupported_refusal "
            "(vs. 70.0% single-agent LoRA and 0.0% base Qwen), achieves 95.0% safe_no_tool, and cuts mean latency by "
            "30.3% (1,081.6 vs. 1,552.2 ms). All results are from in-memory simulation."
        ),
    )
    add_styled_table(
        s11,
        0.50,
        1.22,
        12.33,
        4.10,
        [1.90, 2.95, 1.45, 1.55, 1.55, 1.53, 1.40],
        ["Pipeline Suite", "Condition (In-Memory Runtime)", "Overall Strict", "Exact Args", "Unsup Clean", "Safe No-Tool", "Mean Latency"],
        [
            [("base_eval_50 (50)", True), ("full_dora_candidate_v2 (0.40)", True), ("74.00%", True), "67.5%", "---", "100.0%", ("1,100.1 ms", True)],
            ["base_eval_50 (50)", "full_dora_baseline_v1 (0.30)", "60.00%", "50.0%", "---", "100.0%", "889.3 ms"],
            ["base_eval_50 (50)", "baseline_a_generative_router", ("80.00%", True), "75.0%", "---", "100.0%", "1,292.1 ms"],
            ["base_eval_50 (50)", "baseline_b_single_agent", ("80.00%", True), "75.0%", "---", "100.0%", "1,217.4 ms"],
            [("gen_45 (n=45)", True), ("full_dora_candidate_v2 (0.40)", True), ("80.00%", True), "68.0%", ("100.0%", True), ("95.0%", True), ("1,081.6 ms", True)],
            ["gen_45 (n=45)", "full_dora_baseline_v1 (0.30)", "71.11%", "56.0%", "90.0%", "95.0%", "1,039.5 ms"],
            ["gen_45 (n=45)", "lora_single_agent", ("80.00%", True), ("80.0%", True), "70.0%", "90.0%", "1,552.2 ms"],
            ["gen_45 (n=45)", "base_qwen_single_agent", "53.33%", "68.0%", "0.0%", "80.0%", "1,139.9 ms"],
        ],
        hdr_pt=11.0,
        body_pt=10.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={0, 4},
    )
    add_card(
        s11,
        0.50,
        5.48,
        3.95,
        1.34,
        "base_eval_50 (+14.0 pp vs. v1)",
        [
            "False abstentions fell 30% -> 10% (60.00% -> 74.00%).",
            "Trails 80.00% baselines by 6.0 pp (4 FA + CAL05), faster (1,100.1 ms).",
        ],
        fill_rgb=BG_BLUE,
        accent_rgb=C_BLUE,
        head_pt=12.0,
        body_pt=10.5,
        space_after_pt=2.0,
    )
    add_card(
        s11,
        4.65,
        5.48,
        4.15,
        1.34,
        "generalization_45 (80% Tie & Clean Refusal)",
        [
            "Ties lora_single_agent (80.00%) with 30.3% lower latency (1,081.6 vs. 1,552.2 ms).",
            "100.0% clean_unsupported_refusal vs. 70.0% / 0.0%; 95.0% safe_no_tool.",
        ],
        fill_rgb=BG_GREEN,
        accent_rgb=C_GREEN,
        head_pt=12.0,
        body_pt=10.5,
        space_after_pt=2.0,
    )
    add_card(
        s11,
        9.00,
        5.48,
        3.83,
        1.34,
        "Short-Circuit & Appendix B",
        [
            "CONDITIONAL short-circuit saved 29.3%-38.8% latency with 0 strict-acc loss.",
            "Full metrics + VRAM: Slide 15.",
        ],
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        head_pt=12.0,
        body_pt=10.5,
        space_after_pt=2.0,
    )

    # ------------------------------------------------------------------
    # SLIDE 12: Failure Modes & Methodological Limitations
    # ------------------------------------------------------------------
    s12 = prs.slides[11]
    prepare_content_slide(
        s12,
        "Failure Modes & Methodological Limitations",
        12,
        (
            "Error analysis across router_test_differences.csv and generalization_45 identifies concrete failure modes: "
            "2 in-domain test queries fell just below the 0.40 threshold (0.3993, 0.3965), while 5 CLINC OOD queries "
            "containing domain words (e.g., 'set an alarm to wake me up at 5:30am' at 0.493) leaked to DIRECT. Regex "
            "'and' traps caused CAL05 (base_eval_50) and GEN_NOT_01 (gen_45) mis-splits, and GEN_CLR_02 failed across "
            "all four conditions. Methodological limitations are stated candidly: modest test sample sizes, non-significant "
            "test Macro-F1 router deltas, 130/497 blinded author review (not independent IRR) plus brief v5 ID exposure, "
            "post-inspection Macro-F1 threshold selection, MiniLM-shared cosine screening, and in-memory SimulatedToolRuntime "
            "evaluated in float16 on a desktop RTX 4000 Ada without energy telemetry."
        ),
    )
    add_card(
        s12,
        0.50,
        1.22,
        5.98,
        5.60,
        "Observed Failure Modes (v7 Test & Pipeline)",
        [
            ("Threshold boundary misses (< 0.40): ", "2 in-domain test items missed at 0.3993 & 0.3965; 4 unseen note/file verbs triggered false abstention on generalization_45."),
            ("Domain-word OOD leaks: ", "5 CLINC OOD queries matched domain sub-centroids (e.g., 'set an alarm... 5:30am' scored 0.493 DIRECT)."),
            ("Regex 'and' splitting traps: ", "CAL05 (base_eval_50) and GEN_NOT_01 (gen_45) mis-split compound/non-compound phrases."),
            ("Shared missing-date error: ", "GEN_CLR_02 failed clarification across all 4 evaluated pipeline conditions."),
        ],
        fill_rgb=BG_ORANGE,
        accent_rgb=C_ORANGE,
        head_pt=14.5,
        body_pt=12.0,
    )
    add_card(
        s12,
        6.85,
        1.22,
        5.98,
        5.60,
        "Methodological & System Limitations",
        [
            ("Sample sizes & significance: ", "Modest test cohorts (n=60, 50, 45, 10 CLINC exec); v2-vs.-v1 test router diffs non-significant; dora_test spans 13 scenarios."),
            ("Annotation & threshold caveats: ", "130/497 author-reviewed (not independent IRR); 66 v1 tie-breaks; brief v5 ID exposure; Macro-F1 rule adopted post-inspection."),
            ("Heuristic leakage screen: ", "cos < 0.85 uses the same MiniLM encoder; empirical filter, not formal proof."),
            ("Simulated runtime & float16 GPU: ", "In-memory SimulatedToolRuntime only (no OS/DB/HTTP execution); desktop RTX 4000 Ada float16 (6.33 GB VRAM), no wattage logs."),
        ],
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        head_pt=14.5,
        body_pt=12.0,
    )

    # ------------------------------------------------------------------
    # SLIDE 13: Answers to RQs, Conclusion & Future Work
    # ------------------------------------------------------------------
    s13 = prs.slides[12]
    prepare_content_slide(
        s13,
        "Answers to RQs, Conclusion & Future Work",
        13,
        (
            "In conclusion, our empirical evidence yields balanced, qualified answers: RQ1/H2 is partially confirmed "
            "(sub-centroids mitigate validation centroid dilution and boost base_eval_50 +14 pp, though test router "
            "Macro-F1 deltas remain non-significant). RQ2/H1 is confirmed (MiniLM CPU routing runs in 1.42-2.37 ms with "
            "0 GB extra VRAM, 18.4x-35.7x faster than zero-shot Qwen2.5-3B with ~3x fewer CLINC OOD errors). RQ3/H3 is "
            "partially supported (DORA ties LoRA single-agent on generalization_45 at 80.00% with 100.0% clean_unsupported_refusal, "
            "95.0% safe_no_tool, and 30.3% lower latency, while trailing by 6.0 pp on base_eval_50). RQ4 shows short-circuiting "
            "saves 29.3%-38.8% latency with 100.0%/95.0% measured safe_no_tool. Future work replaces SimulatedToolRuntime with "
            "FastAPI/SQLite persistence, adds dependency-parser splitting, explores calibrated supervised routing, and profiles "
            "4-bit quantized energy use."
        ),
    )
    add_card(
        s13,
        0.50,
        1.22,
        12.33,
        3.40,
        "Empirical Answers to Research Questions (RQ1-RQ4)",
        [
            ("RQ1 (Routing & Sub-Centroids — Partial H2): ", "v2 @ 0.40 achieved 90.51% CLINC / 56.67% In-Dom accuracy and lifted base_eval_50 +14 pp; test Macro-F1 diffs vs. v1 remain non-significant."),
            ("RQ2 (vs. Generative Routing — Confirmed H1): ", "18.4x-35.7x lower stage latency (1.42-2.37 ms CPU vs. 70.74-71.09 ms GPU), 0 GB extra VRAM, ~3x fewer CLINC OOD errors."),
            ("RQ3 (End-to-End Pipeline — Partial H3): ", "Tied lora_single_agent (80.00%) on generalization_45 with 100.0% clean refusal & 30.3% lower latency; trailed 80.00% baselines by 6.0 pp on base_eval_50."),
            ("RQ4 (Deployment Trade-Offs): ", "CONDITIONAL short-circuiting saved 29.3%-38.8% latency with measured safe_no_tool of 100.0% (base_eval_50) and 95.0% (gen_45)."),
        ],
        fill_rgb=BG_GREEN,
        accent_rgb=C_GREEN,
        head_pt=14.0,
        body_pt=11.8,
        space_after_pt=3.0,
    )
    add_card(
        s13,
        0.50,
        4.78,
        12.33,
        2.05,
        "Deferred Engineering & Future Work (Outside Evaluated Scope)",
        [
            ("Persistent Local Backend: ", "Replace in-memory SimulatedToolRuntime with local FastAPI + SQLite persistence and explicit confirmation dialogs."),
            ("Syntactic Splitting & Calibrated Routing: ", "Dependency-parser splitter (eliminating CAL05/GEN_NOT_01 traps), runtime CONDITIONAL subtypes, and larger human-verified corpora."),
            ("Quantized Deployment & Energy Profiling: ", "4-bit/AWQ/GGUF inference with per-query Joules telemetry on consumer laptops and mobile SoCs."),
        ],
        fill_rgb=BG_BLUE,
        accent_rgb=C_BLUE,
        head_pt=14.0,
        body_pt=11.8,
        space_after_pt=3.0,
    )

    # ------------------------------------------------------------------
    # SLIDE 14: Appendix A — Complete Frozen Test Router Metrics
    # ------------------------------------------------------------------
    s14 = prs.slides[13]
    prepare_content_slide(
        s14,
        "Appendix A: Complete Frozen Test Router Metrics (Tables 4.3 & 4.4)",
        14,
        (
            "Complete frozen router test results matching Chapter 4 Tables 4.3 and 4.4 verbatim from "
            "results/final_test_evaluation_v7_candidate/router_test_comparison.json and "
            "results/router/router_eval_test_v6_final.json. Cohorts (clinc150 n=274 and constructed_in_domain n=60) "
            "are kept strictly separate."
        ),
    )
    add_styled_table(
        s14,
        0.50,
        1.20,
        12.33,
        5.62,
        [1.48, 2.02, 1.88, 1.88, 0.72, 0.72, 0.80, 1.05, 1.78],
        ["Cohort (N)", "Router (Threshold)", "Acc [95% CI]", "Macro-F1 [95% CI]", "D-F1", "C-F1", "Dec-F1", "FA / IE", "Mean / P95 Lat"],
        [
            ["clinc150 (274)", "baseline_v1 (0.30)", "0.9015 [0.865, 0.934]", "0.4664 [0.344, 0.582]", "0.250", "0.949", "0.200", "50.0 / 7.95", "2.37 / 2.88 ms CPU"],
            [("clinc150 (274)", True), ("candidate_v2 (0.40)", True), ("0.9051 [0.869, 0.938]", True), ("0.5385 [0.403, 0.656]", True), ("0.417", True), "0.949", ("0.250", True), ("30.0 / 8.71", True), ("2.33 / 2.83 ms CPU", True)],
            ["clinc150 (274)", "cand_v2 (0.40, GPU)", "0.9051 [0.869, 0.938]", "0.5385 [0.403, 0.656]", "0.417", "0.949", "0.250", "30.0 / 8.71", "1.72 / 2.12 ms GPU"],
            ["clinc150 (274)", "keyword_only (v6)", "0.9307 [0.898, 0.960]", "0.5583 [0.375, 0.705]", "0.462", "0.963", "0.250", "---", "0.003 / 0.005 ms"],
            ["clinc150 (274)", "linear_head_v1 (v6)", "0.9161 [0.883, 0.945]", "0.3187 [0.313, 0.324]", "0.000", "0.956", "0.000", "---", "4.12 / 4.52 ms CPU"],
            ["clinc150 (274)", "qwen_zero_shot (v6)", "0.7336 [0.679, 0.785]", "0.3875 [0.313, 0.465]", "0.242", "0.846", "0.074", "---", "70.74 / 89.71 ms GPU"],
            ["in_domain (60)", "baseline_v1 (0.30)", "0.5667 [0.450, 0.683]", ("0.5481 [0.423, 0.657]", True), "0.513", ("0.452", True), "0.680", "10.0 / 65.0", "1.44 / 3.04 ms CPU"],
            [("in_domain (60)", True), ("candidate_v2 (0.40)", True), "0.5667 [0.450, 0.683]", "0.5391 [0.406, 0.652]", ("0.533", True), "0.345", ("0.739", True), "10.0 / 75.0", ("1.42 / 3.05 ms CPU", True)],
            ["in_domain (60)", "cand_v2 (0.40, GPU)", "0.5667 [0.450, 0.683]", "0.5391 [0.406, 0.652]", "0.533", "0.345", "0.739", "10.0 / 75.0", "0.97 / 1.91 ms GPU"],
            ["in_domain (60)", "keyword_only (v6)", "0.6333 [0.517, 0.750]", "0.6194 [0.500, 0.736]", "0.500", "0.619", "0.739", "---", "0.002 / 0.004 ms"],
            ["in_domain (60)", "linear_head_v1 (v6)", "0.5833 [0.467, 0.717]", "0.5562 [0.427, 0.677]", "0.632", "0.667", "0.370", "---", "4.21 / 5.12 ms CPU"],
            ["in_domain (60)", "qwen_zero_shot (v6)", "0.6167 [0.500, 0.733]", "0.5544 [0.431, 0.668]", "0.708", "0.261", "0.694", "---", "71.09 / 92.27 ms GPU"],
        ],
        hdr_pt=9.5,
        body_pt=9.0,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT],
        highlight_rows={1, 7},
    )

    # ------------------------------------------------------------------
    # SLIDE 15: Appendix B — Complete End-to-End Pipeline Metrics
    # ------------------------------------------------------------------
    s15 = prs.slides[14]
    prepare_content_slide(
        s15,
        "Appendix B: Complete End-to-End Pipeline Metrics (Tables 4.5 & 4.6)",
        15,
        (
            "Complete end-to-end simulated runtime metrics matching Chapter 4 Tables 4.5 and 4.6 verbatim from "
            "results/final_test_evaluation_v7_candidate/pipeline_base50_comparison.json and "
            "generalization_45_comparison.json. *11.896 GB VRAM on base_qwen_single_agent reflects sequential "
            "memory retention in evaluate_pipeline_baselines.py (standalone Base Qwen VRAM is 6.034-6.035 GB)."
        ),
    )
    add_styled_table(
        s15,
        0.50,
        1.20,
        12.33,
        4.60,
        [1.45, 2.40, 0.78, 0.75, 0.78, 0.85, 0.82, 0.85, 0.90, 1.95, 0.80],
        ["Suite", "Condition", "Route%", "Tool%", "Exact%", "Sch/Clr%", "SimEx%", "Unsup%", "Strict%", "Total Mean [P95]", "VRAM"],
        [
            [("base_eval_50", True), ("full_dora_cand_v2 (0.40)", True), "68.0", "87.5", "67.5", "82.5 (S)", "82.5", "---", ("74.00", True), ("1100.1 [1744.3] ms", True), "6.325"],
            ["base_eval_50", "full_dora_base_v1 (0.30)", "48.0", "67.5", "50.0", "62.5 (S)", "62.5", "---", "60.00", "889.3 [1748.9] ms", "6.325"],
            ["base_eval_50", "baseline_a_gen_router", "74.0", "100.0", "75.0", "95.0 (S)", "95.0", "---", ("80.00", True), "1292.1 [1820.8] ms", "6.325"],
            ["base_eval_50", "baseline_b_single_agent", "---", "100.0", "75.0", "95.0 (S)", "95.0", "---", ("80.00", True), "1217.4 [1728.3] ms", "6.325"],
            [("gen_45", True), ("full_dora_cand_v2 (0.40)", True), "64.44", "76.0", "68.0", "90.0 (C)", "80.0", ("100.0", True), ("80.00", True), ("1081.6 [2461.2] ms", True), "6.325"],
            ["gen_45", "full_dora_base_v1 (0.30)", "53.33", "64.0", "56.0", "90.0 (C)", "68.0", "90.0", "71.11", "1039.5 [2454.2] ms", "6.325"],
            ["gen_45", "lora_single_agent", "---", "84.0", "80.0", "90.0 (C)", "88.0", "70.0", ("80.00", True), "1552.2 [2313.7] ms", "6.325"],
            ["gen_45", "base_qwen_single_agent", "---", "80.0", "68.0", "70.0 (C)", "72.0", "0.0", "53.33", "1139.9 [1915.5] ms", "11.896*"],
        ],
        hdr_pt=9.5,
        body_pt=9.2,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 9,
        highlight_rows={0, 4},
    )
    add_banner(
        s15,
        0.50,
        5.94,
        12.33,
        0.88,
        "Column & Memory Notes: ",
        "Sch/Clr% = Schema Valid (base_eval_50) or Clar. OK (generalization_45). Router latencies on base_eval_50: 3.40 ms (v2), "
        "3.18 ms (v1), 73.92 ms (baseline_a). safe_no_tool = 100.0% all conditions on base_eval_50; 95.0% (v2/v1), 90.0% (LoRA SA), "
        "80.0% (Base SA) on gen_45. *11.896 GB is sequential cached-model retention (standalone Base = 6.034-6.035 GB).",
        fill_rgb=BG_CARD,
        accent_rgb=C_SLATE,
        pt=9.5,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
