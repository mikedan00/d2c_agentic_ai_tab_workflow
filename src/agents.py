from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .llm import LLMClient
from .rag import SimpleRAG


@dataclass
class AgentResult:
    agent: str
    summary: str
    evidence: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.75


class BaseAgent:
    name = "base"
    def __init__(self, llm: LLMClient, rag: SimpleRAG):
        self.llm = llm
        self.rag = rag


class SearchAgent(BaseAgent):
    name = "search_agent"
    def run(self, question: str) -> AgentResult:
        chunks = self.rag.search(question)
        evidence = [f"{c.source} score={c.score:.3f}: {c.text[:250]}" for c in chunks]
        return AgentResult(self.name, "RAG 기반으로 내부 지식과 분석 기준을 검색했습니다.", evidence, {"chunks": evidence}, 0.8)


class DataAnalysisAgent(BaseAgent):
    name = "analysis_agent"
    def run(self, question: str, sales: pd.DataFrame, competitors: pd.DataFrame) -> AgentResult:
        df = sales.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["conversion_rate"] = df["orders"] / df["visits"]
        df["roas"] = df["revenue"] / df["ad_spend"]
        df["aov"] = df["revenue"] / df["orders"]
        by_product = df.groupby("product").agg(
            revenue=("revenue", "sum"), orders=("orders", "sum"), visits=("visits", "sum"), ad_spend=("ad_spend", "sum"),
            avg_discount=("discount_rate", "mean"), stockout_days=("stockout_flag", "sum")
        ).reset_index()
        by_product["conversion_rate"] = by_product["orders"] / by_product["visits"]
        by_product["roas"] = by_product["revenue"] / by_product["ad_spend"]
        total = {
            "revenue": float(df["revenue"].sum()),
            "orders": int(df["orders"].sum()),
            "conversion_rate": float(df["orders"].sum() / df["visits"].sum()),
            "roas": float(df["revenue"].sum() / df["ad_spend"].sum()),
            "stockout_days": int(df["stockout_flag"].sum()),
        }
        worst = by_product.sort_values("roas").iloc[0].to_dict()
        comp_pressure = competitors[competitors["estimated_media_pressure"].isin(["high"])]
        summary = (
            f"전체 매출 {total['revenue']:,.0f}원, 주문 {total['orders']}건, CVR {total['conversion_rate']:.2%}, "
            f"ROAS {total['roas']:.2f}입니다. ROAS 최저 상품은 {worst['product']}이며, "
            f"경쟁사 high pressure 일수는 {len(comp_pressure)}일입니다."
        )
        evidence = ["sales.csv 집계 KPI", "competitor_promos.csv 경쟁 프로모션 압박 지표"]
        return AgentResult(self.name, summary, evidence, {"total": total, "by_product": by_product.to_dict("records")}, 0.86)


class ScenarioAgent(BaseAgent):
    name = "scenario_agent"
    def run(self, question: str, sales: pd.DataFrame) -> AgentResult:
        base = sales["revenue"].sum()
        ad = sales["ad_spend"].sum()
        scenarios = []
        for discount_lift, cvr_lift, ad_lift in [(0.03, 0.05, 0.00), (0.05, 0.09, 0.10), (0.00, 0.03, -0.10)]:
            revenue = base * (1 + cvr_lift) * (1 - discount_lift)
            spend = ad * (1 + ad_lift)
            gross_proxy = revenue * 0.32 - spend
            scenarios.append({
                "scenario": f"discount+{discount_lift:.0%}/cvr+{cvr_lift:.0%}/ad+{ad_lift:.0%}",
                "revenue": float(revenue),
                "ad_spend": float(spend),
                "profit_proxy": float(gross_proxy),
            })
        best = max(scenarios, key=lambda x: x["profit_proxy"])
        return AgentResult(self.name, f"손익 proxy 기준 최적 시나리오는 {best['scenario']}입니다.", ["매출×마진율 32% - 광고비 proxy"], {"scenarios": scenarios, "best": best}, 0.72)


class ValidationAgent(BaseAgent):
    name = "validation_agent"
    def run(self, results: list[AgentResult]) -> AgentResult:
        issues = []
        for r in results:
            if r.confidence < 0.6:
                issues.append(f"{r.agent}: 낮은 신뢰도")
            if not r.evidence:
                issues.append(f"{r.agent}: 근거 부족")
        summary = "검증 통과: 모든 핵심 분석에 근거와 신뢰도 점수가 있습니다." if not issues else "검증 이슈: " + "; ".join(issues)
        return AgentResult(self.name, summary, [r.agent for r in results], {"issues": issues}, 0.9 if not issues else 0.55)


class InsightAgent(BaseAgent):
    name = "insight_agent"
    def run(self, question: str, results: list[AgentResult]) -> AgentResult:
        context = "\n\n".join([f"[{r.agent}] {r.summary}\n근거: {r.evidence}" for r in results])
        prompt = (
            "D2C 성과분석 책임자처럼 핵심 인사이트, 근본 원인, 실행 액션을 한국어로 간결히 정리하세요.\n"
            f"질문: {question}\n분석결과:\n{context}"
        )
        answer = self.llm.chat([
            {"role": "system", "content": "You are a senior D2C analytics AI agent."},
            {"role": "user", "content": prompt},
        ])
        actions = [
            "재고 부족 발생 상품은 광고 예산을 즉시 하향하고 대체 상품 추천을 노출",
            "경쟁사 high pressure 기간에는 직접 가격인하보다 쿠폰·번들·멤버십 혜택 우선 적용",
            "ROAS 하위 상품은 소재/타겟/랜딩 개선 A/B 테스트 실행",
        ]
        return AgentResult(self.name, answer, ["멀티 에이전트 결과 종합"], {"actions": actions}, 0.82)
