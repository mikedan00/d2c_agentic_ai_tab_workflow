
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .agents import (
    AgentResult,
    AnalysisContext,
    DataAnalysisAgent,
    InsightAgent,
    MarketEventAgent,
    ScenarioAgent,
    SearchAgent,
    ValidationAgent,
)
from .config import DATA_DIR
from .graph_memory import Activity, GraphMemory
from .llm import LLMClient
from .rag import SimpleRAG


class D2CAgentOrchestrator:
    """D2C Agentic AI workflow.

    UX stages:
    1) question/request
    2) D2C site and market event collection
    3) RAG data search
    4) multi-agent analysis and validation
    5) insight/action proposal
    6) report automation
    """

    def __init__(self, sales_path: Path | None = None, competitor_path: Path | None = None, context: AnalysisContext | None = None):
        self.llm = LLMClient()
        self.rag = SimpleRAG()
        self.memory = GraphMemory()
        self.context = context or AnalysisContext()
        self.sales_path = sales_path or DATA_DIR / "sample_d2c_sales.csv"
        self.competitor_path = competitor_path or DATA_DIR / "competitor_promos.csv"
        self.sales = pd.read_csv(self.sales_path)
        self.competitors = pd.read_csv(self.competitor_path)
        self.search_agent = SearchAgent(self.llm, self.rag)
        self.market_event_agent = MarketEventAgent(self.llm, self.rag)
        self.analysis_agent = DataAnalysisAgent(self.llm, self.rag)
        self.scenario_agent = ScenarioAgent(self.llm, self.rag)
        self.validation_agent = ValidationAgent(self.llm, self.rag)
        self.insight_agent = InsightAgent(self.llm, self.rag)

    def decompose_task(self, question: str) -> list[str]:
        q = question.lower()
        steps = ["질문/요청 정규화"]
        if self.context.company or self.context.product or any(k in q for k in ["프로모션", "이벤트", "공식몰", "d2c", "사이트", "경쟁"]):
            steps.append("D2C 사이트/프로모션 수집")
        steps.append("RAG 데이터검색")
        if any(k in q for k in ["매출", "성과", "원인", "분석", "roas", "cvr", "전환", "구매"]):
            steps.append("D2C KPI 분석")
        if any(k in q for k in ["시나리오", "프로모션", "경쟁", "손익", "예측", "가격", "이벤트"]):
            steps.append("프로모션/경쟁 대응 시나리오")
        steps += ["분석 검증", "인사이트/액션 제안", "보고서 자동화", "그래프 메모리 강화"]
        return steps

    def prepare_request(self, question: str) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            question = "최근 D2C 성과를 분석하고 개선 액션을 제안해줘"
        steps = self.decompose_task(question)
        recommendation = self.memory.recommend_next("RAG 데이터검색", self.search_agent.name)
        return {
            "question": question,
            "context": self.context.__dict__,
            "workflow_steps": steps,
            "llm_available": self.llm.available(),
            "recommended_next_from_memory": recommendation,
            "demo_data_notice": "기본 sample_d2c_sales.csv는 실회사/실제품명이 아닌 Demo Product A/B 익명 샘플입니다. 실제 결론은 업로드된 운영 CSV 또는 외부 연동 데이터 기준으로만 단정합니다.",
        }

    def step_market_events(self) -> dict[str, Any]:
        market = self.market_event_agent.run(self.context)
        return {
            "stage": "D2C 사이트/프로모션 수집",
            "result": market.__dict__,
            "agent_results": [market],
            "activity": Activity("D2C 사이트/프로모션 수집", self.market_event_agent.name, market.data, success=market.confidence >= 0.4).__dict__,
        }

    def step_search(self, question: str) -> dict[str, Any]:
        search = self.search_agent.run(question, self.context)
        return {
            "stage": "데이터검색",
            "result": search.__dict__,
            "agent_results": [search],
            "activity": Activity("RAG 데이터검색", self.search_agent.name, search.data).__dict__,
        }

    def step_analysis_validation(self, question: str, prior_results: list[AgentResult] | None = None) -> dict[str, Any]:
        results: list[AgentResult] = list(prior_results or [])
        analysis = self.analysis_agent.run(question, self.sales, self.competitors, self.context)
        scenario = self.scenario_agent.run(question, self.sales, self.context)
        results.extend([analysis, scenario])
        validation = self.validation_agent.run(results)
        results.append(validation)
        return {
            "stage": "분석/검증",
            "result": validation.__dict__,
            "agent_results": results,
            "activities": [
                Activity("D2C KPI 분석", self.analysis_agent.name, analysis.data).__dict__,
                Activity("프로모션/경쟁 대응 시나리오", self.scenario_agent.name, scenario.data).__dict__,
                Activity("분석 검증", self.validation_agent.name, validation.data, success=validation.confidence >= 0.6).__dict__,
            ],
        }

    def step_insight(self, question: str, prior_results: list[AgentResult]) -> dict[str, Any]:
        insight = self.insight_agent.run(question, prior_results, self.context)
        results = list(prior_results) + [insight]
        return {
            "stage": "인사이트/액션 제안",
            "result": insight.__dict__,
            "agent_results": results,
            "actions": insight.data.get("actions", []),
            "activity": Activity("인사이트/액션 제안", self.insight_agent.name, insight.data).__dict__,
        }

    def run_until_insight(self, question: str) -> dict[str, Any]:
        request = self.prepare_request(question)
        market_stage = self.step_market_events()
        search_stage = self.step_search(request["question"])
        prior = market_stage["agent_results"] + search_stage["agent_results"]
        analysis_stage = self.step_analysis_validation(request["question"], prior)
        insight_stage = self.step_insight(request["question"], analysis_stage["agent_results"])
        return {
            "request": request,
            "market_stage": self._serializable_stage(market_stage),
            "search_stage": self._serializable_stage(search_stage),
            "analysis_stage": self._serializable_stage(analysis_stage),
            "insight_stage": self._serializable_stage(insight_stage),
            "agent_results": insight_stage["agent_results"],
        }

    @staticmethod
    def _serializable_stage(stage: dict[str, Any]) -> dict[str, Any]:
        out = dict(stage)
        out.pop("agent_results", None)
        return out

    def run(self, question: str) -> dict[str, Any]:
        request = self.prepare_request(question)
        market_stage = self.step_market_events()
        search_stage = self.step_search(request["question"])
        analysis_stage = self.step_analysis_validation(request["question"], market_stage["agent_results"] + search_stage["agent_results"])
        insight_stage = self.step_insight(request["question"], analysis_stage["agent_results"])

        results: list[AgentResult] = insight_stage["agent_results"]
        activities = [
            Activity("D2C 사이트/프로모션 수집", self.market_event_agent.name, market_stage["result"].get("data", {}), success=market_stage["result"].get("confidence", 0) >= 0.4),
            Activity("RAG 데이터검색", self.search_agent.name, search_stage["result"].get("data", {})),
            Activity("D2C KPI 분석", self.analysis_agent.name, analysis_stage["agent_results"][2].data),
            Activity("프로모션/경쟁 대응 시나리오", self.scenario_agent.name, analysis_stage["agent_results"][3].data),
            Activity("분석 검증", self.validation_agent.name, analysis_stage["result"].get("data", {}), success=analysis_stage["result"].get("confidence", 0) >= 0.6),
            Activity("인사이트/액션 제안", self.insight_agent.name, insight_stage["result"].get("data", {})),
        ]

        output = {
            "question": request["question"],
            "context": request["context"],
            "demo_data_notice": request["demo_data_notice"],
            "steps": request["workflow_steps"],
            "stage_outputs": {
                "1_question_request": request,
                "2_market_event_collection": self._serializable_stage(market_stage),
                "3_data_search": self._serializable_stage(search_stage),
                "4_analysis_validation": self._serializable_stage(analysis_stage),
                "5_insight_actions": self._serializable_stage(insight_stage),
            },
            "results": [r.__dict__ for r in results],
            "final_answer": insight_stage["result"]["summary"],
            "actions": insight_stage.get("actions", []),
            "memory_before_recommendation": request["recommended_next_from_memory"],
        }
        self.memory.reinforce_trace(request["question"], activities, output)
        output["memory_stats"] = self.memory.stats()
        output["graph_gexf"] = str(self.memory.export_gexf())
        output["stage_outputs"]["6_report_automation"] = {
            "stage": "보고서 자동화",
            "available_formats": ["docx", "pptx", "gexf"],
            "graph_gexf": output["graph_gexf"],
            "memory_stats": output["memory_stats"],
        }
        return output
