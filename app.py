from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.agents import AgentResult
from src.config import DATA_DIR, RUNTIME_DIR, settings
from src.graph_memory import GraphMemory
from src.orchestrator import D2CAgentOrchestrator
from src.report_generator import generate_ppt_report, generate_word_report

st.set_page_config(page_title="D2C Agentic AI", layout="wide", page_icon="🧠")
st.title("🧠 D2C Agentic AI Brain")
st.caption("Gemma 4 LLM + RAG + Multi-Agent + Graph Memory Reinforcement + Report Automation")


def _result_from_dict(d: dict[str, Any]) -> AgentResult:
    return AgentResult(
        agent=d.get("agent", "unknown"),
        summary=d.get("summary", ""),
        evidence=d.get("evidence", []),
        data=d.get("data", {}),
        confidence=float(d.get("confidence", 0.0)),
    )


def get_paths() -> tuple[Path, Path]:
    sales_path = DATA_DIR / "sample_d2c_sales.csv"
    comp_path = DATA_DIR / "competitor_promos.csv"
    uploaded_sales = st.session_state.get("uploaded_sales_bytes")
    uploaded_comp = st.session_state.get("uploaded_comp_bytes")
    if uploaded_sales:
        sales_path = RUNTIME_DIR / "uploaded_sales.csv"
        sales_path.write_bytes(uploaded_sales)
    if uploaded_comp:
        comp_path = RUNTIME_DIR / "uploaded_competitors.csv"
        comp_path.write_bytes(uploaded_comp)
    return sales_path, comp_path


def get_orchestrator() -> D2CAgentOrchestrator:
    sales_path, comp_path = get_paths()
    return D2CAgentOrchestrator(sales_path=sales_path, competitor_path=comp_path)


def render_stage_result(stage: dict[str, Any]) -> None:
    result = stage.get("result", {})
    if result:
        st.markdown(f"**Agent:** `{result.get('agent')}`  |  **Confidence:** `{result.get('confidence')}`")
        st.write(result.get("summary", ""))
        if result.get("evidence"):
            st.markdown("**근거**")
            for e in result.get("evidence", []):
                st.markdown(f"- {e}")
        if result.get("data"):
            with st.expander("구조화 데이터 보기"):
                st.json(result.get("data"))


def run_full_workflow() -> None:
    orchestrator = get_orchestrator()
    result = orchestrator.run(st.session_state["question"])
    st.session_state["full_result"] = result
    st.session_state["request_stage"] = result["stage_outputs"]["1_question_request"]
    st.session_state["search_stage"] = result["stage_outputs"]["2_data_search"]
    st.session_state["analysis_stage"] = result["stage_outputs"]["3_analysis_validation"]
    st.session_state["insight_stage"] = result["stage_outputs"]["4_insight_actions"]
    st.session_state["report_stage"] = result["stage_outputs"]["5_report_automation"]


with st.sidebar:
    st.header("⚙️ 실행 설정")
    st.write(f"Provider: `{settings.llm_provider}`")
    st.write(f"Model: `{settings.hf_model_id}`")
    st.info("HF_TOKEN이 없으면 Mock LLM으로 동작하지만 RAG/분석/보고서는 실행됩니다.")
    sales_uploader = st.file_uploader("D2C Sales CSV", type=["csv"], key="sales_csv")
    comp_uploader = st.file_uploader("Competitor Promo CSV", type=["csv"], key="comp_csv")
    if sales_uploader:
        st.session_state["uploaded_sales_bytes"] = sales_uploader.getvalue()
    if comp_uploader:
        st.session_state["uploaded_comp_bytes"] = comp_uploader.getvalue()
    if st.button("전체 워크플로우 실행", type="primary", use_container_width=True):
        run_full_workflow()
    if st.button("세션 결과 초기화", use_container_width=True):
        for key in ["request_stage", "search_stage", "analysis_stage", "insight_stage", "report_stage", "full_result"]:
            st.session_state.pop(key, None)
        st.rerun()

sales_path, comp_path = get_paths()
sales = pd.read_csv(sales_path)
sales["date"] = pd.to_datetime(sales["date"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Revenue", f"{sales['revenue'].sum():,.0f}원")
m2.metric("Orders", f"{sales['orders'].sum():,.0f}")
m3.metric("CVR", f"{sales['orders'].sum() / sales['visits'].sum():.2%}")
m4.metric("ROAS", f"{sales['revenue'].sum() / sales['ad_spend'].sum():.2f}")

arch = Path("assets/d2c_agentic_ai_architecture.svg")
if arch.exists():
    with st.expander("시스템 아키텍처 보기", expanded=False):
        st.image(str(arch), use_container_width=True)

st.session_state.setdefault(
    "question",
    "최근 D2C 매출과 ROAS를 분석하고 경쟁사 프로모션을 고려한 다음 주 액션을 제안해줘",
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. 질문/요청",
    "2. 데이터검색",
    "3. 분석/검증",
    "4. 인사이트/액션 제안",
    "5. 보고서 자동화",
])

with tab1:
    st.subheader("1. 질문/요청 : 자연어로 질문")
    st.session_state["question"] = st.text_area(
        "분석하고 싶은 D2C 비즈니스 질문을 입력하세요.",
        value=st.session_state["question"],
        height=120,
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        if st.button("질문 분석/업무 분해", type="primary"):
            orchestrator = get_orchestrator()
            st.session_state["request_stage"] = orchestrator.prepare_request(st.session_state["question"])
    with c2:
        st.caption("질문을 업무 단위로 분해하고, 그래프 메모리에서 추천 흐름을 조회합니다.")
    if "request_stage" in st.session_state:
        req = st.session_state["request_stage"]
        st.markdown("**분해된 업무 흐름**")
        for i, step in enumerate(req["workflow_steps"], start=1):
            st.markdown(f"{i}. {step}")
        st.markdown("**그래프 메모리 추천 경로**")
        st.json(req.get("recommended_next_from_memory", []))

with tab2:
    st.subheader("2. 데이터검색 : RAG 기반 데이터 탐색")
    fig = px.line(sales, x="date", y="revenue", color="product", markers=True, title="Product Revenue Trend")
    st.plotly_chart(fig, use_container_width=True)
    if st.button("RAG 검색 실행", type="primary"):
        orchestrator = get_orchestrator()
        if "request_stage" not in st.session_state:
            st.session_state["request_stage"] = orchestrator.prepare_request(st.session_state["question"])
        st.session_state["search_stage"] = orchestrator.step_search(st.session_state["question"])
    if "search_stage" in st.session_state:
        render_stage_result(st.session_state["search_stage"])

with tab3:
    st.subheader("3. 분석/검증 : 멀티 Agent 분석 및 검증")
    st.markdown("분석 Agent가 KPI/원인을 계산하고, 예측 Agent가 프로모션 시나리오를 만들며, 검증 Agent가 근거와 신뢰도를 점검합니다.")
    if st.button("분석/검증 실행", type="primary"):
        orchestrator = get_orchestrator()
        prior: list[AgentResult] = []
        if "search_stage" not in st.session_state:
            st.session_state["search_stage"] = orchestrator.step_search(st.session_state["question"])
        search_result = st.session_state["search_stage"].get("result")
        if search_result:
            prior.append(_result_from_dict(search_result))
        st.session_state["analysis_stage"] = orchestrator.step_analysis_validation(st.session_state["question"], prior)
    if "analysis_stage" in st.session_state:
        stage = st.session_state["analysis_stage"]
        render_stage_result(stage)
        results = stage.get("agent_results", [])
        for r in results:
            rd = r if isinstance(r, dict) else r.__dict__
            with st.expander(f"{rd.get('agent')} / confidence={rd.get('confidence')}"):
                st.write(rd.get("summary"))
                st.json(rd.get("data", {}))

with tab4:
    st.subheader("4. 인사이트/액션 제안 : 핵심 인사이트 및 개선안 도출")
    if st.button("인사이트/액션 생성", type="primary"):
        orchestrator = get_orchestrator()
        prior: list[AgentResult] = []
        if "analysis_stage" not in st.session_state:
            if "search_stage" not in st.session_state:
                st.session_state["search_stage"] = orchestrator.step_search(st.session_state["question"])
            search_prior = [_result_from_dict(st.session_state["search_stage"]["result"])]
            st.session_state["analysis_stage"] = orchestrator.step_analysis_validation(st.session_state["question"], search_prior)
        for r in st.session_state["analysis_stage"].get("agent_results", []):
            prior.append(_result_from_dict(r) if isinstance(r, dict) else r)
        st.session_state["insight_stage"] = orchestrator.step_insight(st.session_state["question"], prior)
    if "insight_stage" in st.session_state:
        render_stage_result(st.session_state["insight_stage"])
        st.markdown("**추천 액션 아이템**")
        for a in st.session_state["insight_stage"].get("actions", []):
            st.markdown(f"- {a}")

with tab5:
    st.subheader("5. 보고서 자동화 : 템플릿 기반 리포트 생성")
    st.markdown("Word, PPT, 그래프 메모리 파일을 생성하고 다운로드합니다.")
    if st.button("보고서 생성", type="primary"):
        run_full_workflow()
    if "full_result" in st.session_state:
        result = st.session_state["full_result"]
        word = generate_word_report(result)
        ppt = generate_ppt_report(result)
        gexf = Path(result["graph_gexf"])
        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button("Word 보고서 다운로드", data=word.read_bytes(), file_name=word.name)
        with c2:
            st.download_button("PPT 보고서 다운로드", data=ppt.read_bytes(), file_name=ppt.name)
        with c3:
            st.download_button("Graph GEXF 다운로드", data=gexf.read_bytes(), file_name=gexf.name)
        st.markdown("**그래프 메모리 강화 상태**")
        st.json(result.get("memory_stats", {}))
        mem = GraphMemory()
        st.markdown("**RAG 데이터검색 이후 추천되는 다음 업무 흐름**")
        st.json(mem.recommend_next("RAG 데이터검색", "search_agent"))
        with st.expander("최종 실행 결과 JSON"):
            st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")
    else:
        st.info("보고서 생성을 누르면 1~4단계를 자동 실행한 뒤 파일을 생성합니다.")
