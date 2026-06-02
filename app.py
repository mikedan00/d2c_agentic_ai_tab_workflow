from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.agents import AgentResult, AnalysisContext
from src.config import DATA_DIR, RUNTIME_DIR, settings
from src.graph_memory import GraphMemory
from src.orchestrator import D2CAgentOrchestrator
from src.report_generator import generate_ppt_report, generate_word_report

st.set_page_config(page_title="D2C Agentic AI", layout="wide", page_icon="🧠")
st.title("🧠 D2C Agentic AI Brain")
st.caption("Gemma 4 LLM + RAG + Multi-Agent + D2C Promotion Collector + Graph Memory + Report Automation")


def _result_from_dict(d: dict[str, Any]) -> AgentResult:
    return AgentResult(
        agent=d.get("agent", "unknown"),
        summary=d.get("summary", ""),
        evidence=d.get("evidence", []),
        data=d.get("data", {}),
        confidence=float(d.get("confidence", 0.0)),
    )


def _manual_urls_from_text(text: str) -> list[str]:
    urls = []
    for line in (text or "").replace(",", "\n").splitlines():
        line = line.strip()
        if line:
            urls.append(line)
    return urls


def _period_from_state() -> tuple[str, str]:
    period = st.session_state.get("analysis_period")
    if isinstance(period, (list, tuple)) and len(period) == 2:
        return str(period[0]), str(period[1])
    return "", ""


def apply_analysis_filters(df: pd.DataFrame, ctx: AnalysisContext) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    source_rows = len(out)
    if ctx.period_start:
        out = out[out["date"] >= pd.to_datetime(ctx.period_start)]
    if ctx.period_end:
        out = out[out["date"] <= pd.to_datetime(ctx.period_end)]
    company_match = False
    if ctx.company and "company" in out.columns:
        mask = out["company"].astype(str).str.contains(ctx.company, case=False, na=False, regex=False)
        if mask.any():
            out = out[mask].copy()
            company_match = True
    product_match = False
    if ctx.product and "product" in out.columns:
        mask = out["product"].astype(str).str.contains(ctx.product, case=False, na=False, regex=False)
        if mask.any():
            out = out[mask].copy()
            product_match = True
    meta = {
        "source_rows": source_rows,
        "filtered_rows": len(out),
        "company_match": company_match,
        "product_match": product_match,
        "period_start": out["date"].min().strftime("%Y-%m-%d") if not out.empty else ctx.period_start,
        "period_end": out["date"].max().strftime("%Y-%m-%d") if not out.empty else ctx.period_end,
        "period_days": int(out["date"].dt.date.nunique()) if not out.empty else 0,
    }
    return out, meta


def calculate_kpis(df: pd.DataFrame) -> dict[str, float]:
    revenue = float(df["revenue"].sum()) if not df.empty else 0.0
    orders = float(df["orders"].sum()) if not df.empty else 0.0
    visits = float(df["visits"].sum()) if not df.empty else 0.0
    ad_spend = float(df["ad_spend"].sum()) if not df.empty else 0.0
    return {
        "revenue": revenue,
        "orders": orders,
        "cvr": 0.0 if visits == 0 else orders / visits,
        "roas": 0.0 if ad_spend == 0 else revenue / ad_spend,
        "ad_spend": ad_spend,
    }


def get_context() -> AnalysisContext:
    # Streamlit은 위젯 생성 이후 동일 key의 session_state 값을 직접 수정하면
    # StreamlitAPIException을 발생시킵니다.
    # 사이드바 입력(company/product)과 탭 입력(company_tab/product_tab)을
    # 서로 직접 덮어쓰지 않고, 실행 시점에 우선순위로 병합합니다.
    company = (
        st.session_state.get("company_tab")
        or st.session_state.get("company")
        or ""
    ).strip()
    product = (
        st.session_state.get("product_tab")
        or st.session_state.get("product")
        or ""
    ).strip()
    period_start, period_end = _period_from_state()
    return AnalysisContext(
        company=company,
        product=product,
        period_start=period_start,
        period_end=period_end,
        manual_d2c_urls=_manual_urls_from_text(st.session_state.get("manual_d2c_urls", "")),
        use_live_web=bool(st.session_state.get("use_live_web", True)),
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
    return D2CAgentOrchestrator(sales_path=sales_path, competitor_path=comp_path, context=get_context())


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
    st.session_state["market_stage"] = result["stage_outputs"]["2_market_event_collection"]
    st.session_state["search_stage"] = result["stage_outputs"]["3_data_search"]
    st.session_state["analysis_stage"] = result["stage_outputs"]["4_analysis_validation"]
    st.session_state["insight_stage"] = result["stage_outputs"]["5_insight_actions"]
    st.session_state["report_stage"] = result["stage_outputs"]["6_report_automation"]


with st.sidebar:
    st.header("⚙️ 실행 설정")
    st.write(f"Provider: `{settings.llm_provider}`")
    st.write(f"Model: `{settings.hf_model_id}`")
    st.info("HF_TOKEN이 없으면 Mock LLM으로 동작하지만 RAG/분석/보고서는 실행됩니다.")

    st.subheader("🎯 분석 대상 입력")
    st.text_input("회사명", value="", placeholder="예: 삼성전자, 애플, Apple", key="company")
    st.text_input("제품명", value="", placeholder="예: Galaxy S, iPhone, TV", key="product")
    st.text_area(
        "수동 D2C URL 추가",
        value="",
        placeholder="예:\nhttps://www.samsung.com/sec/shop/\nhttps://www.apple.com/kr/shop",
        height=90,
        key="manual_d2c_urls",
    )
    st.checkbox("D2C 사이트/프로모션 웹 수집 사용", value=True, key="use_live_web")

    st.subheader("📁 데이터 업로드")
    sales_uploader = st.file_uploader("D2C Sales CSV", type=["csv"], key="sales_csv")
    comp_uploader = st.file_uploader("Competitor Promo CSV", type=["csv"], key="comp_csv")
    if sales_uploader:
        st.session_state["uploaded_sales_bytes"] = sales_uploader.getvalue()
    if comp_uploader:
        st.session_state["uploaded_comp_bytes"] = comp_uploader.getvalue()

    try:
        _sales_for_period = pd.read_csv(get_paths()[0])
        _sales_for_period["date"] = pd.to_datetime(_sales_for_period["date"])
        _min_date = _sales_for_period["date"].min().date()
        _max_date = _sales_for_period["date"].max().date()
        st.date_input(
            "분석 기간",
            value=(_min_date, _max_date),
            min_value=_min_date,
            max_value=_max_date,
            key="analysis_period",
            help="이 기간으로 상단 KPI, 분석 Agent, 시나리오 Agent가 모두 계산됩니다.",
        )
        st.caption(f"현재 CSV 전체 기간: {_min_date} ~ {_max_date}")
    except Exception as exc:
        st.warning(f"기간 필터를 초기화하지 못했습니다: {exc}")

    if st.button("전체 워크플로우 실행", type="primary", use_container_width=True):
        run_full_workflow()
    if st.button("세션 결과 초기화", use_container_width=True):
        for key in ["request_stage", "market_stage", "search_stage", "analysis_stage", "insight_stage", "report_stage", "full_result"]:
            st.session_state.pop(key, None)
        st.rerun()

sales_path, comp_path = get_paths()
sales = pd.read_csv(sales_path)
sales["date"] = pd.to_datetime(sales["date"])

active_context_for_kpi = get_context()
filtered_sales, filter_meta = apply_analysis_filters(sales, active_context_for_kpi)
kpis = calculate_kpis(filtered_sales)

st.caption(
    f"현재 KPI 계산 기준: 기간 {filter_meta['period_start']} ~ {filter_meta['period_end']} "
    f"({filter_meta['period_days']}일), 행 {filter_meta['filtered_rows']}/{filter_meta['source_rows']}건"
)
if active_context_for_kpi.company and "company_match" in filter_meta and not filter_meta["company_match"]:
    st.info(
        f"입력 회사명 '{active_context_for_kpi.company}'가 현재 CSV의 company 컬럼에서 발견되지 않아, "
        "회사 필터 없이 선택 기간 데이터 기준으로 KPI를 표시합니다."
    )
if active_context_for_kpi.product and not filter_meta["product_match"]:
    st.info(
        f"입력 제품명 '{active_context_for_kpi.product}'가 현재 CSV의 product 컬럼에서 발견되지 않아, "
        "제품 필터 없이 선택 기간 데이터 기준으로 KPI를 표시합니다."
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("Revenue", f"{kpis['revenue']:,.0f}원")
m2.metric("Orders", f"{kpis['orders']:,.0f}")
m3.metric("CVR", f"{kpis['cvr']:.2%}")
m4.metric("ROAS", f"{kpis['roas']:.2f}")

arch = Path("assets/d2c_agentic_ai_architecture.svg")
if arch.exists():
    with st.expander("시스템 아키텍처 보기", expanded=False):
        st.image(str(arch), use_container_width=True)

st.session_state.setdefault(
    "question",
    "최근 D2C 매출과 ROAS를 분석하고 경쟁사 프로모션을 고려한 다음 주 액션을 제안해줘",
)

tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "0. 데모 데이터/CSV 양식",
    "1. 질문/요청",
    "2. D2C 사이트/프로모션 수집",
    "3. 데이터검색",
    "4. 분석/검증",
    "5. 인사이트/액션 제안",
    "6. 보고서 자동화",
])

with tab0:
    st.subheader("0. 데모 데이터/CSV 양식")
    st.warning(
        "기본 제공 데이터는 특정 실회사/실제품 매출이 아닌 Demo Product A/B 익명 샘플입니다. "
        "회사명/제품명을 입력해도 실제 성과 수치는 업로드한 CSV에 해당 제품명이 있을 때만 실제 제품 기준으로 계산됩니다.",
        icon="⚠️",
    )
    st.markdown(
        "실제 분석을 하려면 아래 샘플 CSV 양식에 맞춰 사내 D2C Sales 데이터와 "
        "Competitor Promo 데이터를 작성한 뒤, 왼쪽 사이드바의 데이터 업로드 영역에 업로드하세요."
    )

    sales_sample_path = DATA_DIR / "sample_d2c_sales.csv"
    comp_sample_path = DATA_DIR / "competitor_promos.csv"
    sales_template_path = DATA_DIR / "template_d2c_sales.csv"
    comp_template_path = DATA_DIR / "template_competitor_promos.csv"

    st.markdown("### D2C Sales CSV 필수/권장 컬럼")
    sales_schema = pd.DataFrame([
        {"column": "date", "required": "Y", "description": "성과 일자, YYYY-MM-DD"},
        {"column": "company", "required": "권장", "description": "분석 대상 회사명. 예: Samsung Electronics, Apple"},
        {"column": "channel", "required": "Y", "description": "판매 채널. 예: owned_shop, marketplace, app"},
        {"column": "product", "required": "Y", "description": "제품명. 사용자가 입력한 제품명과 매칭되는 기준"},
        {"column": "category", "required": "권장", "description": "제품 카테고리. 예: smartphone, wearable, TV"},
        {"column": "revenue", "required": "Y", "description": "매출 금액"},
        {"column": "orders", "required": "Y", "description": "주문 수"},
        {"column": "visits", "required": "Y", "description": "방문 수. CVR = orders / visits"},
        {"column": "ad_spend", "required": "Y", "description": "광고비. ROAS = revenue / ad_spend"},
        {"column": "discount_rate", "required": "권장", "description": "할인율. 10%면 0.10"},
        {"column": "stockout_flag", "required": "권장", "description": "재고 부족 여부. 1=재고 부족, 0=정상"},
        {"column": "region", "required": "권장", "description": "국가/지역 코드. 예: KR, US"},
    ])
    st.dataframe(sales_schema, use_container_width=True, hide_index=True)
    sales_df = pd.read_csv(sales_sample_path)
    st.markdown("**D2C Sales 샘플 미리보기**")
    st.dataframe(sales_df.head(10), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "샘플 D2C Sales CSV 다운로드",
            data=sales_sample_path.read_bytes(),
            file_name="sample_d2c_sales.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "입력용 D2C Sales 템플릿 다운로드",
            data=sales_template_path.read_bytes(),
            file_name="template_d2c_sales.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("### Competitor Promo CSV 필수/권장 컬럼")
    comp_schema = pd.DataFrame([
        {"column": "date", "required": "Y", "description": "경쟁사 프로모션 관측 일자, YYYY-MM-DD"},
        {"column": "company", "required": "권장", "description": "내부 분석 대상 회사명"},
        {"column": "competitor", "required": "Y", "description": "경쟁사명"},
        {"column": "product_category", "required": "Y", "description": "경쟁 프로모션 대상 카테고리"},
        {"column": "product", "required": "권장", "description": "경쟁 프로모션 관련 제품명"},
        {"column": "price_index", "required": "권장", "description": "자사 기준 가격 지수. 1보다 낮으면 상대적으로 저가"},
        {"column": "promo_type", "required": "Y", "description": "coupon, flash_sale, bundle, trade_in, none 등"},
        {"column": "discount_rate", "required": "권장", "description": "경쟁사 추정 할인율"},
        {"column": "estimated_media_pressure", "required": "Y", "description": "low, medium, high"},
        {"column": "promo_url", "required": "선택", "description": "프로모션 URL"},
        {"column": "note", "required": "선택", "description": "관찰 메모"},
    ])
    st.dataframe(comp_schema, use_container_width=True, hide_index=True)
    comp_df = pd.read_csv(comp_sample_path)
    st.markdown("**Competitor Promo 샘플 미리보기**")
    st.dataframe(comp_df.head(10), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.download_button(
            "샘플 Competitor Promo CSV 다운로드",
            data=comp_sample_path.read_bytes(),
            file_name="sample_competitor_promos.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c4:
        st.download_button(
            "입력용 Competitor Promo 템플릿 다운로드",
            data=comp_template_path.read_bytes(),
            file_name="template_competitor_promos.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("### 업로드 방법")
    st.markdown(
        "1. 위 CSV 양식을 다운로드합니다.\n"
        "2. `company`, `product`, `date`, `revenue`, `orders`, `visits`, `ad_spend` 등을 실제 데이터로 교체합니다.\n"
        "3. 왼쪽 사이드바의 `D2C Sales CSV`, `Competitor Promo CSV`에 업로드합니다.\n"
        "4. 분석 기간과 회사명/제품명을 입력한 뒤 1~6단계를 순차 실행합니다."
    )

with tab1:
    st.subheader("1. 질문/요청 : 자연어로 질문")
    c1, c2 = st.columns(2)
    with c1:
        st.text_input(
            "회사명",
            value=st.session_state.get("company", ""),
            key="company_tab",
            placeholder="예: 삼성전자, 애플, Apple",
        )
    with c2:
        st.text_input(
            "제품명",
            value=st.session_state.get("product", ""),
            key="product_tab",
            placeholder="예: Galaxy S, iPhone, TV",
        )
    active_context = get_context()
    st.caption(
        f"현재 분석 대상: 회사=`{active_context.company or '미입력'}` / "
        f"제품=`{active_context.product or '미입력'}`"
    )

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
        st.markdown("**분석 대상**")
        st.json(req.get("context", {}))
        st.markdown("**분해된 업무 흐름**")
        for i, step in enumerate(req["workflow_steps"], start=1):
            st.markdown(f"{i}. {step}")
        st.markdown("**그래프 메모리 추천 경로**")
        st.json(req.get("recommended_next_from_memory", []))

with tab2:
    st.subheader("2. D2C 사이트/프로모션 수집")
    st.markdown(
        "사용자가 입력한 회사명과 제품명을 바탕으로 공식 D2C 후보 사이트를 추정하고, "
        "프로모션/할인/쿠폰/이벤트/보상판매/런칭 등의 키워드를 수집합니다."
    )
    st.caption("운영 배포에서는 사내 크롤러 정책, 승인된 Search API, robots 정책을 반영하는 방식으로 교체하는 것이 안전합니다.")
    if st.button("D2C 사이트/프로모션 수집 실행", type="primary"):
        orchestrator = get_orchestrator()
        st.session_state["market_stage"] = orchestrator.step_market_events()
    if "market_stage" in st.session_state:
        render_stage_result(st.session_state["market_stage"])
        data = st.session_state["market_stage"].get("result", {}).get("data", {})
        findings = data.get("findings", [])
        if findings:
            rows = []
            for f in findings:
                rows.append({
                    "url": f.get("url"),
                    "status": f.get("status"),
                    "title": f.get("title"),
                    "matched_keywords": ", ".join(f.get("matched_keywords", [])[:8]),
                    "snippet": " | ".join(f.get("snippets", [])[:2]),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab3:
    st.subheader("3. 데이터검색 : RAG 기반 데이터 탐색")
    if filtered_sales.empty:
        st.warning("선택한 기간/제품 조건에 해당하는 매출 데이터가 없습니다.")
    else:
        fig = px.line(filtered_sales, x="date", y="revenue", color="product", markers=True, title="Filtered Product Revenue Trend")
        st.plotly_chart(fig, use_container_width=True)
    if st.button("RAG 검색 실행", type="primary"):
        orchestrator = get_orchestrator()
        if "request_stage" not in st.session_state:
            st.session_state["request_stage"] = orchestrator.prepare_request(st.session_state["question"])
        st.session_state["search_stage"] = orchestrator.step_search(st.session_state["question"])
    if "search_stage" in st.session_state:
        render_stage_result(st.session_state["search_stage"])

with tab4:
    st.subheader("4. 분석/검증 : 멀티 Agent 분석 및 검증")
    st.markdown("시장 이벤트 Agent, 검색 Agent, KPI 분석 Agent, 시나리오 Agent, 검증 Agent가 협업합니다.")
    if st.button("분석/검증 실행", type="primary"):
        orchestrator = get_orchestrator()
        prior: list[AgentResult] = []
        if "market_stage" not in st.session_state:
            st.session_state["market_stage"] = orchestrator.step_market_events()
        if "search_stage" not in st.session_state:
            st.session_state["search_stage"] = orchestrator.step_search(st.session_state["question"])
        for key in ["market_stage", "search_stage"]:
            result = st.session_state[key].get("result")
            if result:
                prior.append(_result_from_dict(result))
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

with tab5:
    st.subheader("5. 인사이트/액션 제안 : 핵심 인사이트 및 개선안 도출")
    if st.button("인사이트/액션 생성", type="primary"):
        orchestrator = get_orchestrator()
        if "analysis_stage" not in st.session_state:
            if "market_stage" not in st.session_state:
                st.session_state["market_stage"] = orchestrator.step_market_events()
            if "search_stage" not in st.session_state:
                st.session_state["search_stage"] = orchestrator.step_search(st.session_state["question"])
            prior = [_result_from_dict(st.session_state["market_stage"]["result"]), _result_from_dict(st.session_state["search_stage"]["result"])]
            st.session_state["analysis_stage"] = orchestrator.step_analysis_validation(st.session_state["question"], prior)
        prior_results: list[AgentResult] = []
        for r in st.session_state["analysis_stage"].get("agent_results", []):
            prior_results.append(_result_from_dict(r) if isinstance(r, dict) else r)
        st.session_state["insight_stage"] = orchestrator.step_insight(st.session_state["question"], prior_results)
    if "insight_stage" in st.session_state:
        render_stage_result(st.session_state["insight_stage"])
        st.markdown("**추천 액션 아이템**")
        for a in st.session_state["insight_stage"].get("actions", []):
            st.markdown(f"- {a}")

with tab6:
    st.subheader("6. 보고서 자동화 : 템플릿 기반 리포트 생성")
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
        st.info("보고서 생성을 누르면 1~5단계를 자동 실행한 뒤 파일을 생성합니다.")
