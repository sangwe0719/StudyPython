import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (HRFlowable, Paragraph, SimpleDocTemplate, Spacer)

from content import DOCS

pdfmetrics.registerFont(UnicodeCIDFont("HYGothic-Medium"))
pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
G, M = "HYGothic-Medium", "HYSMyeongJo-Medium"
NAVY = colors.HexColor("#1F3A5F")

title = ParagraphStyle("t", fontName=G, fontSize=20, leading=26, textColor=NAVY, spaceAfter=4)
sub = ParagraphStyle("s", fontName=G, fontSize=10.5, leading=15, textColor=colors.HexColor("#666666"))
h2 = ParagraphStyle("h", fontName=G, fontSize=13.5, leading=19, textColor=NAVY, spaceBefore=12, spaceAfter=5)
body = ParagraphStyle("b", fontName=M, fontSize=11, leading=18, spaceAfter=6)
bullet = ParagraphStyle("u", parent=body, leftIndent=12, firstLineIndent=-9, spaceAfter=3)
ref = ParagraphStyle("r", fontName=G, fontSize=9, leading=13, textColor=colors.HexColor("#666666"))


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def footer(c, doc):
    c.saveState()
    c.setFont(G, 8.5)
    c.setFillColor(colors.HexColor("#888888"))
    c.drawString(20 * mm, 12 * mm, doc.title)
    c.drawRightString(A4[0] - 20 * mm, 12 * mm, f"{doc.page}")
    c.restoreState()


def build(name, out_dir):
    t, s, sections, refs = DOCS[name]
    path = out_dir / f"{name}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=t, author="야구 RAG 학습자료",
                            leftMargin=20 * mm, rightMargin=20 * mm, topMargin=20 * mm, bottomMargin=20 * mm)
    story = [Paragraph(esc(t), title), Paragraph(esc(s), sub), Spacer(1, 4),
             HRFlowable(width="100%", thickness=1.2, color=NAVY), Spacer(1, 6)]
    for head, items in sections:
        story.append(Paragraph(esc(head), h2))
        for it in items:
            if it.startswith("- "):
                story.append(Paragraph("• " + esc(it[2:]), bullet))
            else:
                story.append(Paragraph(esc(it), body))
    story += [Spacer(1, 10), HRFlowable(width="100%", thickness=0.5, color=colors.grey),
              Paragraph("참고 자료", ParagraphStyle("rh", parent=ref, fontSize=9.5, spaceBefore=4))]
    story += [Paragraph("· " + esc(r), ref) for r in refs]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for n in DOCS:
        print(build(n, out))  # 사용법: python tools/make_pdfs.py data
