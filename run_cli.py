from __future__ import annotations

import argparse
import json

from src.orchestrator import D2CAgentOrchestrator
from src.report_generator import generate_ppt_report, generate_word_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="최근 D2C 매출 하락 원인을 분석하고 다음 주 프로모션 액션을 제안해줘")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    orchestrator = D2CAgentOrchestrator()
    result = orchestrator.run(args.question)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.report:
        print("WORD:", generate_word_report(result))
        print("PPT:", generate_ppt_report(result))


if __name__ == "__main__":
    main()
