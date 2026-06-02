from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document
from pptx import Presentation

from .config import RUNTIME_DIR


def generate_word_report(result: dict[str, Any], path: Path | None = None) -> Path:
    path = path or RUNTIME_DIR / "d2c_agent_report.docx"
    doc = Document()
    doc.add_heading("D2C Agentic AI 성과 분석 보고서", level=1)
    doc.add_paragraph(f"질문: {result['question']}")
    ctx = result.get("context", {})
    if ctx:
        doc.add_paragraph(f"분석 대상: 회사={ctx.get('company', '') or '미지정'} / 제품={ctx.get('product', '') or '미지정'}")
    if result.get("demo_data_notice"):
        doc.add_paragraph("주의: " + result["demo_data_notice"])
    doc.add_heading("최종 답변", level=2)
    doc.add_paragraph(result["final_answer"])
    doc.add_heading("실행 액션", level=2)
    for action in result.get("actions", []):
        doc.add_paragraph(action, style="List Bullet")
    doc.add_heading("에이전트별 결과", level=2)
    for r in result.get("results", []):
        doc.add_heading(r["agent"], level=3)
        doc.add_paragraph(r["summary"])
        doc.add_paragraph("근거: " + "; ".join(r.get("evidence", [])))
    doc.save(path)
    return path


def generate_ppt_report(result: dict[str, Any], path: Path | None = None) -> Path:
    path = path or RUNTIME_DIR / "d2c_agent_report.pptx"
    prs = Presentation()
    title_slide = prs.slides.add_slide(prs.slide_layouts[0])
    title_slide.shapes.title.text = "D2C Agentic AI 분석 보고서"
    ctx = result.get("context", {})
    title_slide.placeholders[1].text = result["question"] + (f"\n회사: {ctx.get('company', '') or '미지정'} / 제품: {ctx.get('product', '') or '미지정'}" if ctx else "")

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "핵심 인사이트"
    slide.placeholders[1].text = result["final_answer"][:900]

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "추천 액션"
    slide.placeholders[1].text = "\n".join(f"• {a}" for a in result.get("actions", []))

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "검증 및 메모리"
    slide.placeholders[1].text = f"Memory stats: {result.get('memory_stats')}\nGraph: {result.get('graph_gexf')}"
    prs.save(path)
    return path
