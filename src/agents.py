
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .llm import LLMClient
from .market_event_collector import MarketEventReport, collect_market_events
from .rag import SimpleRAG


@dataclass
class AgentResult:
    agent: str
    summary: str
    evidence: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.75


@dataclass
class AnalysisContext:
    company: str = ""
    product: str = ""
    period_start: str = ""
    period_end: str = ""
    manual_d2c_urls: list[str] = field(default_factory=list)
    use_live_web: bool = False

    def label(self) -> str:
        parts = []
        if self.company:
            parts.append(f"회사={self.company}")
        if self.product:
            parts.append(f"제품={self.product}")
        if self.period_start or self.period_end:
            parts.append(f"기간={self.period_start or '시작일 미지정'}~{self.period_end or '종료일 미지정'}")
        return ", ".join(parts) if parts else "데모 분석 컨텍스트"


class BaseAgent:
    name = "base"

    def __init__(self, llm: LLMClient, rag: SimpleRAG):
        self.llm = llm
        self.rag = rag


class SearchAgent(BaseAgent):
    name = "search_agent"

    def run(self, question: str, context: AnalysisContext | None = None) -> AgentResult:
        ctx = context or AnalysisContext()
        query = " ".join(x for x in [question, ctx.company, ctx.product] if x)
        chunks = self.rag.search(query)
        evidence = [f"{c.source} score={c.score:.3f}: {c.text[:250]}" for c in chunks]
        summary = "RAG 기반으로 내부 지식, KPI 정의, 분석 기준을 검색했습니다."
        if ctx.company or ctx.product:
            summary += f" 분석 대상: {ctx.label()}."
        return AgentResult(self.name, summary, evidence, {"chunks": evidence, "context": ctx.__dict__}, 0.8)


class MarketEventAgent(BaseAgent):
    name = "market_event_agent"

    def run(self, context: AnalysisContext) -> AgentResult:
        report: MarketEventReport = collect_market_events(
            company=context.company,
            product=context.product,
            manual_urls=context.manual_d2c_urls,
        )
        findings = [f.__dict__ for f in report.findings]
        status_hint = "실시간 웹 수집 결과" if context.use_live_web else "후보 사이트 기반 수집 결과"
        summary = f"{status_hint}: {report.summary}"
        evidence = report.evidence or ["D2C 후보 사이트 없음"]
        return AgentResult(
            self.name,
            summary,
            evidence,
            {
                "company": report.company,
                "product": report.product,
                "candidate_sites": report.candidate_sites,
                "findings": findings,
                "note": "검색 API가 아닌 공식 사이트 후보/수동 URL/도메인 추정 기반입니다. 운영 배포에서는 승인된 Search API 또는 사내 크롤러 정책으로 교체하세요.",
            },
            report.confidence,
        )




def _filter_period(df: pd.DataFrame, ctx: AnalysisContext) -> tuple[pd.DataFrame, dict[str, str]]:
    out = df.copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
        if ctx.period_start:
            out = out[out["date"] >= pd.to_datetime(ctx.period_start)]
        if ctx.period_end:
            out = out[out["date"] <= pd.to_datetime(ctx.period_end)]
        if not out.empty:
            period = {
                "start": out["date"].min().strftime("%Y-%m-%d"),
                "end": out["date"].max().strftime("%Y-%m-%d"),
                "days": str(out["date"].dt.date.nunique()),
            }
        else:
            period = {"start": ctx.period_start, "end": ctx.period_end, "days": "0"}
    else:
        period = {"start": "date 컬럼 없음", "end": "date 컬럼 없음", "days": "unknown"}
    return out, period


def _apply_company_product_filter(df: pd.DataFrame, ctx: AnalysisContext) -> tuple[pd.DataFrame, dict[str, bool]]:
    out = df.copy()
    company_match = False
    product_match = False
    if ctx.company and "company" in out.columns:
        mask = out["company"].astype(str).str.contains(ctx.company, case=False, na=False, regex=False)
        if mask.any():
            out = out[mask].copy()
            company_match = True
    if ctx.product and "product" in out.columns:
        mask = out["product"].astype(str).str.contains(ctx.product, case=False, na=False, regex=False)
        if mask.any():
            out = out[mask].copy()
            product_match = True
    return out, {"company_match": company_match, "product_match": product_match}


def _safe_ratio(num: float, den: float) -> float:
    return 0.0 if not den else float(num / den)

class DataAnalysisAgent(BaseAgent):
    name = "analysis_agent"

    def run(self, question: str, sales: pd.DataFrame, competitors: pd.DataFrame, context: AnalysisContext | None = None) -> AgentResult:
        ctx = context or AnalysisContext()
        df, period = _filter_period(sales, ctx)
        if df.empty:
            return AgentResult(self.name, "선택한 기간에 해당하는 매출 데이터가 없습니다. 기간 필터 또는 업로드 CSV를 확인하세요.", ["sales.csv date 필터 결과 0건"], {"total": {}, "period": period, "context": ctx.__dict__}, 0.35)

        filtered_df, match_info = _apply_company_product_filter(df, ctx)
        # 회사/제품 필터는 해당 컬럼과 값이 실제 데이터에 존재할 때만 적용합니다.
        # 존재하지 않으면 전체 기간 데이터 기준으로 계산하고 Validation Agent가 단정 방지 경고를 냅니다.
        focus_df = filtered_df if not filtered_df.empty else df
        product_match = match_info["product_match"]
        company_match = match_info["company_match"]
        df = focus_df.copy()

        df["conversion_rate"] = df["orders"] / df["visits"]
        df["roas"] = df["revenue"] / df["ad_spend"]
        df["aov"] = df["revenue"] / df["orders"]

        by_product = df.groupby("product").agg(
            revenue=("revenue", "sum"),
            orders=("orders", "sum"),
            visits=("visits", "sum"),
            ad_spend=("ad_spend", "sum"),
            avg_discount=("discount_rate", "mean"),
            stockout_days=("stockout_flag", "sum"),
        ).reset_index()
        by_product["conversion_rate"] = by_product["orders"] / by_product["visits"]
        by_product["roas"] = by_product["revenue"] / by_product["ad_spend"]

        total_df = df
        total = {
            "revenue": float(total_df["revenue"].sum()),
            "orders": int(total_df["orders"].sum()),
            "conversion_rate": _safe_ratio(float(total_df["orders"].sum()), float(total_df["visits"].sum())),
            "roas": _safe_ratio(float(total_df["revenue"].sum()), float(total_df["ad_spend"].sum())),
            "stockout_days": int(total_df["stockout_flag"].sum()),
        }
        worst = by_product.sort_values("roas").iloc[0].to_dict()
        comp_df, comp_period = _filter_period(competitors, ctx) if "date" in competitors.columns else (competitors.copy(), {"start": "date 컬럼 없음", "end": "date 컬럼 없음", "days": "unknown"})
        comp_pressure = comp_df[comp_df["estimated_media_pressure"].astype(str).str.lower().isin(["high"])]

        if company_match or product_match:
            matched = []
            if company_match:
                matched.append(f"회사 '{ctx.company}'")
            if product_match:
                matched.append(f"제품 '{ctx.product}'")
            scope = "업로드/연결 데이터에서 " + ", ".join(matched) + " 매칭 행을 기준으로"
        elif ctx.company or ctx.product:
            scope = (
                f"사용자 입력 대상({ctx.label()})을 분석 컨텍스트로 사용했습니다. "
                "단, 현재 CSV에서 해당 회사/제품 매칭 행을 찾지 못해 선택 기간 전체 데이터 기준으로 계산했습니다."
            )
        else:
            scope = "익명화된 데모 데이터 기준으로"

        summary = (
            f"분석 기간 {period['start']}~{period['end']} ({period['days']}일) 기준, "
            f"{scope} 매출 {total['revenue']:,.0f}원, 주문 {total['orders']}건, CVR {total['conversion_rate']:.2%}, "
            f"ROAS {total['roas']:.2f}입니다. 데모 데이터 내 ROAS 최저 상품군은 {worst['product']}이며, "
            f"동일 기간 경쟁사 high pressure 일수는 {len(comp_pressure)}일입니다."
        )
        evidence = ["sample_d2c_sales.csv 또는 업로드 sales.csv 집계 KPI", "competitor_promos.csv 경쟁 프로모션 압박 지표"]
        if not (company_match or product_match) and (ctx.company or ctx.product):
            evidence.append("현재 CSV에서 입력 회사/제품 매칭 행을 찾지 못함")
        return AgentResult(self.name, summary, evidence, {"total": total, "period": period, "competitor_period": comp_period, "by_product": by_product.to_dict("records"), "company_match": company_match, "product_match": product_match, "context": ctx.__dict__}, 0.84 if (company_match or product_match) else 0.76)


class ScenarioAgent(BaseAgent):
    name = "scenario_agent"

    def run(self, question: str, sales: pd.DataFrame, context: AnalysisContext | None = None) -> AgentResult:
        ctx = context or AnalysisContext()
        df, period = _filter_period(sales, ctx)
        if df.empty:
            return AgentResult(self.name, "선택 기간에 해당하는 데이터가 없어 시나리오를 계산하지 않았습니다.", ["sales.csv date 필터 결과 0건"], {"scenarios": [], "period": period}, 0.35)
        filtered_df, match_info = _apply_company_product_filter(df, ctx)
        if not filtered_df.empty and (match_info["company_match"] or match_info["product_match"]):
            df = filtered_df.copy()
        base = df["revenue"].sum()
        ad = df["ad_spend"].sum()
        scenarios = []
        for discount_lift, cvr_lift, ad_lift, label in [
            (0.03, 0.05, 0.00, "소폭 할인+전환 개선"),
            (0.05, 0.09, 0.10, "공격 프로모션+광고 증액"),
            (0.00, 0.03, -0.10, "가격 유지+광고 효율화"),
        ]:
            revenue = base * (1 + cvr_lift) * (1 - discount_lift)
            spend = ad * (1 + ad_lift)
            gross_proxy = revenue * 0.32 - spend
            scenarios.append({
                "scenario": f"{label} / discount+{discount_lift:.0%}/cvr+{cvr_lift:.0%}/ad+{ad_lift:.0%}",
                "revenue": float(revenue),
                "ad_spend": float(spend),
                "profit_proxy": float(gross_proxy),
            })
        best = max(scenarios, key=lambda x: x["profit_proxy"])
        target = f" ({ctx.label()})" if ctx.company or ctx.product else ""
        return AgentResult(self.name, f"손익 proxy 기준 최적 시나리오{target}는 {best['scenario']}입니다.", ["매출×가정 마진율 32% - 광고비 proxy"], {"scenarios": scenarios, "best": best, "period": period}, 0.72)


class ValidationAgent(BaseAgent):
    name = "validation_agent"

    def run(self, results: list[AgentResult]) -> AgentResult:
        issues = []
        for r in results:
            if r.confidence < 0.6:
                issues.append(f"{r.agent}: 낮은 신뢰도")
            if not r.evidence:
                issues.append(f"{r.agent}: 근거 부족")
        # Guardrail against over-claiming demo data as real market data.
        for r in results:
            if r.agent == "analysis_agent":
                ctx = r.data.get("context", {})
                if ctx.get("company") and not r.data.get("company_match", False):
                    issues.append("analysis_agent: 입력 회사명이 현재 CSV에 없어 실제 회사 성과로 단정할 수 없음")
                if ctx.get("product") and not r.data.get("product_match", False):
                    issues.append("analysis_agent: 입력 제품명이 현재 CSV에 없어 실제 제품 성과로 단정할 수 없음")
        summary = "검증 통과: 모든 핵심 분석에 근거와 신뢰도 점수가 있습니다." if not issues else "검증 이슈: " + "; ".join(issues)
        return AgentResult(self.name, summary, [r.agent for r in results], {"issues": issues}, 0.9 if not issues else 0.62)


class InsightAgent(BaseAgent):
    name = "insight_agent"

    def run(self, question: str, results: list[AgentResult], context: AnalysisContext | None = None) -> AgentResult:
        ctx = context or AnalysisContext()
        context_text = "\n\n".join([f"[{r.agent}] {r.summary}\n근거: {r.evidence}" for r in results])
        guardrail = (
            "기본 샘플 데이터가 사용된 경우 특정 실회사/실제품 매출 사실처럼 단정하지 말고, '데모 데이터 기준' 또는 '업로드 데이터 기준'을 명확히 표시하세요."
        )
        prompt = (
            "D2C 성과분석 책임자처럼 핵심 인사이트, 근본 원인, 실행 액션을 한국어로 간결히 정리하세요.\n"
            f"분석 대상: {ctx.label()}\n"
            f"주의사항: {guardrail}\n"
            f"질문: {question}\n분석결과:\n{context_text}"
        )
        answer = self.llm.chat([
            {"role": "system", "content": "You are a senior D2C analytics AI agent. Never present demo data as real company performance."},
            {"role": "user", "content": prompt},
        ])
        actions = [
            "입력 회사/제품의 공식 D2C 페이지와 프로모션 키워드를 먼저 확인하고 내부 성과 데이터와 교차 검증",
            "ROAS 하위 상품군은 소재/타겟/랜딩 개선 A/B 테스트 실행",
            "경쟁사 또는 공식몰 이벤트 기간에는 직접 가격인하보다 쿠폰·번들·멤버십 혜택 우선 검토",
        ]
        if ctx.product:
            actions.insert(0, f"'{ctx.product}'가 실제 sales.csv에 존재하는지 확인하고, 없으면 해당 제품 성과 데이터 업로드 후 재분석")
        return AgentResult(self.name, answer, ["멀티 에이전트 결과 종합", "데모 데이터 단정 방지 검증 규칙"], {"actions": actions}, 0.82)
