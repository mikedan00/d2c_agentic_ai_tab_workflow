from __future__ import annotations

import argparse
import json

from src.agents import AnalysisContext
from src.orchestrator import D2CAgentOrchestrator
from src.report_generator import generate_ppt_report, generate_word_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="최근 D2C 매출 하락 원인을 분석하고 다음 주 프로모션 액션을 제안해줘")
    parser.add_argument("--company", default="", help="분석 대상 회사명, 예: 삼성전자, Apple")
    parser.add_argument("--product", default="", help="분석 대상 제품명, 예: iPhone, Galaxy S")
    parser.add_argument("--url", action="append", default=[], help="수동 D2C URL. 여러 번 지정 가능")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    context = AnalysisContext(company=args.company, product=args.product, manual_d2c_urls=args.url, use_live_web=True)
    orchestrator = D2CAgentOrchestrator(context=context)
    result = orchestrator.run(args.question)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.report:
        print("WORD:", generate_word_report(result))
        print("PPT:", generate_ppt_report(result))


if __name__ == "__main__":
    main()
