from pathlib import Path

from src.orchestrator import D2CAgentOrchestrator
from src.report_generator import generate_ppt_report, generate_word_report


def test_orchestrator_smoke():
    result = D2CAgentOrchestrator().run("D2C 매출 원인 분석과 액션 제안")
    assert result["final_answer"]
    assert result["memory_stats"]["nodes"] >= 5
    assert Path(result["graph_gexf"]).exists()


def test_reports_smoke():
    result = D2CAgentOrchestrator().run("보고서 생성 테스트")
    assert generate_word_report(result).exists()
    assert generate_ppt_report(result).exists()
