"""生成**标记版**（彩色改动）docx：新内容蓝色、更正内容红色、其余黑色。

复用 md2docx 的渲染（标题/段落/表格/图/公式/下标上标），但对「新内容」整段标蓝、
对「更正内容」整段/句子标红。颜色在图例里说明。

用法（WSL，eht 环境）：
    python experiments/make_marked_docx.py --in docs/paper_english.md --out docs/EHT_FlowWarp_paper_MARKED.docx
"""
import argparse
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.shared import Inches, Mm, Pt, RGBColor

import md2docx as M  # 复用 _MATH_MAP/_emit_math/_math_to_text/_set_tnr_run/_set_tnr_style

BLUE = RGBColor(0x1F, 0x3D, 0xC0)   # 新内容
RED = RGBColor(0xC0, 0x00, 0x00)    # 更正/改写内容
BLACK = RGBColor(0, 0, 0)

# ---- 标记规则 ----

# 新子节（含标题，整节标蓝，直到下一个同/高级标题）
NEW_SECTIONS = [
    "5.8 Detection sensitivity",
    "5.9 Sgr A\\*",
    "5.10 Relative motion",
]

# 新段落（整段标蓝）
NEW_PARAGRAPH_PREFIX = [
    "**Software-defect reproduction.**",
    "**Real Sgr A\\*.**",
    "**Detection-sensitivity calibration.**",
    "**Relevance to planetary science.**",
    "**Table 2b.**",
    "**Table 6.**",
]

# 更正段落（整段标红）
RED_PARAGRAPH_PREFIX = [
    "Explicit `grid_sample` warp recovers 77%",
    "Table 2b shows the finite-versus-linearized",
    "All four methods consistently recover a static source",
    "A correct linearized flow (Horn",
    "Third, the Sgr A\\* demonstration of Section 5.9",
    "**Main methodological claims.**",
]

# 更正句子（在段落内做子串标红；仅摘要与结论里粒度更细的地方）
RED_SUBSTRINGS = [
    "four source bugs in `ehtim` (which we reproduce in isolation)",
    "in the full joint reconstruction through sparse visibilities, by contrast, "
    "the recovered rotation collapses to $0.37^\\circ$/frame",
    "at the center of the galaxy M87 (the radio source M87\\*)",
    "Throughout this paper we write",
    "Its small-angle expansion is",
    "We quantify this boundary by injection calibration",
]


def _color_runs(p, color):
    for r in p.runs:
        r.font.color.rgb = color


def add_runs_colored(p, text, color):
    before = len(p.runs)
    M.add_runs(p, text)
    for r in p.runs[before:]:
        r.font.color.rgb = color


def emit_with_substr_color(p, text, base_color, red_substrs):
    """把 text 里命中 red_substrs 的子串标红，其余用 base_color。"""
    if not red_substrs:
        add_runs_colored(p, text, base_color)
        return
    # 找所有命中区间
    spans = []
    for s in red_substrs:
        start = 0
        while True:
            i = text.find(s, start)
            if i < 0:
                break
            spans.append((i, i + len(s)))
            start = i + 1
    if not spans:
        add_runs_colored(p, text, base_color)
        return
    spans.sort()
    # 合并重叠
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    pos = 0
    for a, b in merged:
        if a > pos:
            add_runs_colored(p, text[pos:a], base_color)
        add_runs_colored(p, text[a:b], RED)
        pos = b
    if pos < len(text):
        add_runs_colored(p, text[pos:], base_color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="md", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.md, encoding="utf-8") as f:
        lines = f.read().splitlines()

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = Mm(30)
    sec.right_margin = Mm(25)
    sec.top_margin = Mm(25)
    sec.bottom_margin = Mm(25)
    for sname, size in [("Normal", 12), ("Title", 16), ("Heading 1", 14), ("Heading 2", 12)]:
        try:
            st = doc.sections[0]._element.getroottree() if False else doc.styles[sname]
            M._set_tnr_style(st)
            st.font.size = Pt(size)
            st.font.color.rgb = BLACK
        except KeyError:
            pass

    usable_in = sec.page_width.inches - sec.left_margin.inches - sec.right_margin.inches
    center_in = usable_in / 2.0
    right_in = usable_in

    def add_equation(eq_text, number, color=BLACK):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        pf.tab_stops.add_tab_stop(Inches(center_in), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Inches(right_in), WD_TAB_ALIGNMENT.RIGHT)
        r0 = p.add_run("\t")
        M._set_tnr_run(r0)
        M._emit_math(p, eq_text, italic=True)
        _color_runs(p, color)
        r2 = p.add_run("\t(" + str(number) + ")")
        M._set_tnr_run(r2)

    # 图例
    lg = doc.add_paragraph()
    r = lg.add_run("Marked revision — ")
    r.bold = True
    r2 = lg.add_run("blue = new content;  ")
    r2.font.color.rgb = BLUE
    r3 = lg.add_run("red = corrected/rewritten content;  ")
    r3.font.color.rgb = RED
    r4 = lg.add_run("black = unchanged.")
    lg.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 状态机
    in_new_section = False   # 当前是否处于「新子节」内（整节标蓝）
    cur_heading_level = 99

    i = 0
    n = len(lines)
    eq_num = 1
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped == "---" or M._is_sep(stripped):
            i += 1
            continue

        # 图
        fm = M._FIGURE.match(stripped)
        if fm:
            caption, path = fm.group(1).strip(), fm.group(2).strip()
            try:
                doc.add_picture(path, width=Inches(4.8))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            except Exception:
                cp = doc.add_paragraph()
                M.add_runs(cp, "[missing figure]")
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            col = BLUE if in_new_section else BLACK
            add_runs_colored(cp, caption, col)
            i += 1
            continue

        # 块级数学
        if stripped.startswith("$$"):
            if stripped.count("$$") >= 2 and len(stripped) > 2:
                eq = stripped.replace("$$", "")
                i += 1
            else:
                buf = stripped
                while i + 1 < n and "$$" not in lines[i + 1]:
                    i += 1
                    buf += " " + lines[i].strip()
                i += 2
                eq = buf.replace("$$", "")
            add_equation(eq, eq_num, color=BLUE if in_new_section else BLACK)
            eq_num += 1
            continue

        # 标题（决定是否进入新子节）
        if stripped.startswith("### "):
            heading = stripped[4:]
            h = doc.add_heading("", level=2)
            in_new_section = any(heading.startswith(s) for s in NEW_SECTIONS)
            cur_heading_level = 3
            add_runs_colored(h, heading, BLUE if in_new_section else BLACK)
            i += 1
            continue
        if stripped.startswith("## "):
            heading = stripped[3:]
            h = doc.add_heading("", level=1)
            in_new_section = False
            cur_heading_level = 2
            add_runs_colored(h, heading, BLACK)
            i += 1
            continue
        if stripped.startswith("# "):
            h = doc.add_heading("", level=0)
            in_new_section = False
            cur_heading_level = 1
            M.add_runs(h, stripped[2:])
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # 表题注
        tcm = M._TABLE_CAP.match(stripped)
        if tcm:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            is_new = any(stripped.startswith(s) for s in NEW_PARAGRAPH_PREFIX)
            add_runs_colored(p, stripped, BLUE if (is_new or in_new_section) else BLACK)
            i += 1
            continue

        # 表格（颜色跟随表题注是否为新）
        if stripped.startswith("|"):
            rows = []
            j = i
            while j < n and lines[j].strip().startswith("|"):
                if M._is_sep(lines[j]):
                    j += 1
                    continue
                rows.append(M._parse_table_row(lines[j]))
                j += 1
            # 判断颜色：向上找最近的表题注是否为新
            tbl_blue = in_new_section
            k = i - 1
            while k >= 0 and not lines[k].strip():
                k -= 1
            if k >= 0 and M._TABLE_CAP.match(lines[k].strip()):
                tbl_blue = tbl_blue or any(
                    lines[k].strip().startswith(s) for s in NEW_PARAGRAPH_PREFIX)
            if rows:
                nc = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=nc)
                table.style = "Table Grid"
                for ri, row in enumerate(rows):
                    for ci in range(nc):
                        cell = table.rows[ri].cells[ci]
                        cell.text = ""
                        txt = row[ci] if ci < len(row) else ""
                        add_runs_colored(cell.paragraphs[0], txt,
                                         BLUE if tbl_blue else BLACK)
            i = j
            continue

        # 块引用 / 列表
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            add_runs_colored(p, stripped.lstrip(">").strip(), BLUE if in_new_section else BLACK)
            i += 1
            continue
        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            add_runs_colored(p, stripped[2:], BLUE if in_new_section else BLACK)
            i += 1
            continue

        # 普通段落：决定整段颜色
        if in_new_section:
            base = BLUE
            red_sub = []
        elif any(stripped.startswith(s) for s in NEW_PARAGRAPH_PREFIX):
            base = BLUE
            red_sub = []
        elif any(stripped.startswith(s) for s in RED_PARAGRAPH_PREFIX):
            base = RED
            red_sub = []
        else:
            base = BLACK
            red_sub = RED_SUBSTRINGS
        p = doc.add_paragraph()
        emit_with_substr_color(p, stripped, base, red_sub)
        i += 1

    doc.save(args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
