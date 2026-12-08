"""把 docs/paper_english.md 转成 Word (.docx) —— 研究生毕业论文格式。

支持：标题/章节标题、段落、加粗/斜体、行内 $math$（LaTeX→Unicode）、
块级 $$math$$（自动编号 (1)(2)...）、表格（`**Table N.**` 题注在表上方）、
内嵌图片（`![**Figure N.** 题注](path)` 图题在图下方）、无序列表、块引用。
字体：Times New Roman，正文 12pt，A4。

用法（WSL，eht 环境，python-docx 已装）：
    python experiments/md2docx.py --in docs/paper_english.md --out docs/EHT_FlowWarp_paper.docx
"""
import argparse
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

# LaTeX -> Unicode 常用符号（把 $...$ 内的数学写成可读文本）。原始字符串 r"\X" = 一个反斜杠 + X
_MATH_MAP = [
    (r"^\circ", "°"), (r"^2", "²"), (r"^3", "³"),
    (r"\mathrm", ""), (r"\mathbf", ""), (r"\rm", ""), (r"\text", ""), (r"\big", ""),
    (r"\left", ""), (r"\right", ""), (r"\mathcal", ""), (r"\vec", ""),
    (r"\chi", "χ"), (r"\mu", "μ"), (r"\lambda", "λ"), (r"\nu", "ν"),
    (r"\Omega", "Ω"), (r"\nabla", "∇"), (r"\Delta", "Δ"), (r"\partial", "∂"),
    (r"\phi", "φ"), (r"\sigma", "σ"), (r"\theta", "θ"), (r"\tau", "τ"),
    (r"\alpha", "α"), (r"\beta", "β"), (r"\gamma", "γ"), (r"\delta", "δ"),
    (r"\epsilon", "ε"), (r"\varepsilon", "ε"), (r"\rho", "ρ"), (r"\kappa", "κ"),
    (r"\eta", "η"), (r"\zeta", "ζ"), (r"\xi", "ξ"), (r"\ell", "ℓ"),
    (r"\pi", "π"), (r"\psi", "ψ"), (r"\infty", "∞"),
    (r"\sum", "Σ"), (r"\int", "∫"), (r"\iint", "∬"),
    (r"\approx", "≈"), (r"\cdot", "·"), (r"\times", "×"), (r"\propto", "∝"),
    (r"\langle", "⟨"), (r"\rangle", "⟩"), (r"\|", "‖"), (r"\rightarrow", "→"),
    (r"\to", "→"), (r"\ll", "≪"), (r"\gg", "≫"), (r"\le", "≤"), (r"\ge", "≥"),
    (r"\pm", "±"), (r"\neq", "≠"), (r"\in", "∈"),
    (r"\exp", "exp"), (r"\ln", "ln"), (r"\log", "log"),
    (r"\min", "min"), (r"\max", "max"), (r"\arg", "arg"),
    (r"\circ", "°"), (r"\cos", "cos"), (r"\sin", "sin"), (r"\qquad", "  "), (r"\quad", "  "),
    (r"\;", " "), (r"\,", " "), (r"\%", "%"), (r"\{", ""), (r"\}", ""),
    (r"\*", "*"), (r"\_", "_"), (r"\^", "^"), (r"\sim", "∼"),
    (r"_ ", "_"),
]


def _math_to_text(s):
    for pat, rep in _MATH_MAP:
        s = s.replace(pat, rep)
    # 去掉花括号分组（_{t} -> _t, ^{2} -> ^2），保留可读的下标/上标
    s = s.replace("{", "").replace("}", "").replace("$", "")
    s = s.replace("_ ", "_")  # 收掉 "_{\rm amp}" 去掉 \rm 后残留的空格
    return s


def _emit_math(p, s, bold=False, italic=True):
    """把 $...$ 内的 LaTeX 数学转成 Unicode，并把 _x/_{x}/^x/^{x} 渲染成 Word 下标/上标。

    先应用 _MATH_MAP（LaTeX 命令→Unicode，**保留** {}/_/^ 以便分组解析），再逐字符把
    _ 解析为下标、^ 解析为上标（{...} 为多字符组）。_MATH_MAP 已把 ^2/^3/^\circ 等
    常见上标转成 Unicode 字符，其余（如 10^4、R_dt、I_{t+1}）用 Word 下标/上标格式。
    """
    s = s.replace("$", "")
    for pat, rep in _MATH_MAP:
        s = s.replace(pat, rep)
    i = 0
    n = len(s)
    buf = []

    def flush():
        if buf:
            r = p.add_run("".join(buf))
            r.bold = bold
            r.italic = italic
            _set_tnr_run(r)
            del buf[:]

    while i < n:
        c = s[i]
        if c in "_^":
            sub = (c == "_")
            flush()
            i += 1
            if i < n and s[i] == "{":
                j = s.find("}", i)
                tok = s[i + 1:j].strip() if j != -1 else s[i + 1:].strip()
                i = j + 1 if j != -1 else n
            else:
                tok = s[i] if i < n else ""
                i += 1
            r = p.add_run(tok)
            r.bold = bold
            r.italic = italic
            r.font.subscript = sub
            r.font.superscript = not sub
            _set_tnr_run(r)
        elif c in "{}":
            i += 1
        else:
            buf.append(c)
            i += 1
    flush()


def _plain_heading(s):
    """标题里的 $...$ / LaTeX 符号也转成可读文本。"""
    return _math_to_text(s.replace("$", ""))


def _set_tnr_run(run):
    """把单个 run 设为 Times New Roman（含西文与东亚回退）。"""
    run.font.name = "Times New Roman"
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "Times New Roman")


def _set_tnr_style(style):
    style.font.name = "Times New Roman"
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "Times New Roman")


def add_runs(p, text):
    """解析 **bold**、*italic*、$math$、`code`，按格式加 run。

    支持嵌套：**bold** 内可再含 $math$（如 "**B $R_{\rm dt}$**"）与 `code`。
    $math$ 走 _emit_math（下标/上标用 Word 格式）；`code` 与普通文本走 _math_to_text。
    """
    token_re = re.compile(r"((?<!\\)\*\*.+?\*\*|(?<!\\)\*[^*]+?\*|\$[^$]+\$|`[^`]+`)")

    def emit_segment(t, bold=False, italic=False):
        """一段无加粗/斜体格式的文本，可能内嵌 $math$ / `code`，递归拆出。"""
        seg_re = re.compile(r"(\$[^$]+\$|`[^`]+`)")
        pos = 0
        for m in seg_re.finditer(t):
            if m.start() > pos:
                r = p.add_run(_math_to_text(t[pos:m.start()]))
                r.bold = bold
                r.italic = italic
                _set_tnr_run(r)
            tok = m.group(0)
            if tok.startswith("$"):
                _emit_math(p, tok[1:-1], bold=bold, italic=True)
            else:  # `code`（内部可能混入 $r_0$ 之类，剥掉 $ 但保留 _ 字面）
                r = p.add_run(_math_to_text(tok[1:-1]))
                r.bold = bold
                r.italic = italic
                _set_tnr_run(r)
            pos = m.end()
        if pos < len(t):
            r = p.add_run(_math_to_text(t[pos:]))
            r.bold = bold
            r.italic = italic
            _set_tnr_run(r)

    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            emit_segment(text[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            emit_segment(tok[2:-2], bold=True)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            emit_segment(tok[1:-1], italic=True)
        elif tok.startswith("$"):
            _emit_math(p, tok[1:-1], italic=True)
        else:  # `code`
            r = p.add_run(_math_to_text(tok[1:-1]))
            _set_tnr_run(r)
        pos = m.end()
    if pos < len(text):
        emit_segment(text[pos:])


def _is_sep(line):
    return bool(re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", line)) and "-" in line


def _parse_table_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


_TABLE_CAP = re.compile(r"^\*\*Table\s+\d+\.\*\*\s*(.*)$")
_FIGURE = re.compile(r"^!\[(.*)\]\((.*)\)\s*$")


def convert(md_path, docx_path):
    with open(md_path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    doc = Document()

    # A4 页面 + 论文常用页边距（上下 2.54cm / 左右 3.17cm，接近 Word 默认，便于排版）
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = Mm(30)
    sec.right_margin = Mm(25)
    sec.top_margin = Mm(25)
    sec.bottom_margin = Mm(25)

    # 字体：Times New Roman，正文 12pt（小四）
    for sname, size in [("Normal", 12), ("Title", 16), ("Heading 1", 14), ("Heading 2", 12)]:
        try:
            st = doc.styles[sname]
            _set_tnr_style(st)
            st.font.size = Pt(size)
            st.font.color.rgb = RGBColor(0, 0, 0)
        except KeyError:
            pass

    # 公式编号制表位（中心 + 右对齐）
    usable_in = sec.page_width.inches - sec.left_margin.inches - sec.right_margin.inches
    center_in = usable_in / 2.0
    right_in = usable_in

    def add_equation(eq_text, number):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        pf.tab_stops.add_tab_stop(Inches(center_in), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Inches(right_in), WD_TAB_ALIGNMENT.RIGHT)
        r0 = p.add_run("\t")
        _set_tnr_run(r0)
        _emit_math(p, eq_text, italic=True)
        r2 = p.add_run("\t(" + str(number) + ")")
        _set_tnr_run(r2)

    i = 0
    n = len(lines)
    eq_num = 1
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue
        if stripped == "---" or _is_sep(stripped):
            i += 1
            continue

        # 内嵌图片 ![caption](path)
        fm = _FIGURE.match(stripped)
        if fm:
            caption, path = fm.group(1).strip(), fm.group(2).strip()
            try:
                doc.add_picture(path, width=Inches(4.8))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            except Exception as e:  # 图缺失只跳过，不中断
                cp = doc.add_paragraph()
                add_runs(cp, "[missing figure: %s]" % e)
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(cp, caption)
            i += 1
            continue

        # 块级数学 $$...$$（自动编号）
        if stripped.startswith("$$"):
            if stripped.count("$$") >= 2 and len(stripped) > 2:
                eq = stripped.replace("$$", "")
                i += 1
            else:
                buf = stripped
                while i + 1 < n and "$$" not in lines[i + 1]:
                    i += 1
                    buf += " " + lines[i].strip()
                i += 2  # 跳过闭合 $$ 行
                eq = buf.replace("$$", "")
            add_equation(eq, eq_num)
            eq_num += 1
            continue

        # 标题（用 add_runs 以便标题里的 $math$ 下标/上标正确渲染）
        if stripped.startswith("### "):
            h = doc.add_heading("", level=2)
            add_runs(h, stripped[4:])
            i += 1
            continue
        if stripped.startswith("## "):
            h = doc.add_heading("", level=1)
            add_runs(h, stripped[3:])
            i += 1
            continue
        if stripped.startswith("# "):
            h = doc.add_heading("", level=0)
            add_runs(h, stripped[2:])
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # 表题注 **Table N.**（在表上方）
        tcm = _TABLE_CAP.match(stripped)
        if tcm:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, stripped)
            i += 1
            continue

        # 表格
        if stripped.startswith("|"):
            rows = []
            j = i
            while j < n and lines[j].strip().startswith("|"):
                if _is_sep(lines[j]):
                    j += 1
                    continue
                rows.append(_parse_table_row(lines[j]))
                j += 1
            if rows:
                nc = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=nc)
                table.style = "Table Grid"
                for ri, row in enumerate(rows):
                    for ci in range(nc):
                        cell = table.rows[ri].cells[ci]
                        cell.text = ""
                        txt = row[ci] if ci < len(row) else ""
                        add_runs(cell.paragraphs[0], txt)
            i = j
            continue

        # 块引用
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            add_runs(p, stripped.lstrip(">").strip())
            for r in p.runs:
                r.italic = True
            i += 1
            continue

        # 无序列表
        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, stripped[2:])
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        add_runs(p, stripped)
        i += 1

    doc.save(docx_path)
    print("saved ->", docx_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="md", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    convert(args.md, args.out)


if __name__ == "__main__":
    main()
