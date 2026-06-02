from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.orchestrator import D2CAgentOrchestrator
from src.report_generator import generate_ppt_report, generate_word_report


def main() -> int:
    q = "최근 D2C 성과를 분석하고 프로모션 시나리오와 액션을 제안해줘"
    result = D2CAgentOrchestrator().run(q)
    assert result["final_answer"]
    assert len(result["results"]) >= 5
    assert result["memory_stats"]["nodes"] >= 5
    assert result["memory_stats"]["edges"] >= 4
    assert Path(result["graph_gexf"]).exists()
    docx = generate_word_report(result)
    pptx = generate_ppt_report(result)
    assert docx.exists() and docx.stat().st_size > 0
    assert pptx.exists() and pptx.stat().st_size > 0
    print(json.dumps({"status": "ok", "memory_stats": result["memory_stats"], "docx": str(docx), "pptx": str(pptx)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
