# D2C Agentic AI Brain - Tab Workflow Edition

D2C 판매/마케팅 성과 분석, 경쟁사 프로모션 대응, 시나리오 손익 시뮬레이션, 보고서 자동화를 수행하는 AI Agent MVP입니다.

이번 버전은 첨부 아키텍처를 반영하여 Streamlit UI를 아래 5개 탭으로 순차 실행할 수 있게 업그레이드했습니다.

1. **질문/요청**: 자연어 질문 입력, 업무 분해, 그래프 메모리 기반 추천 경로 확인
2. **데이터검색**: RAG 기반 내부 지식/분석 기준 검색
3. **분석/검증**: KPI 분석 Agent, 시나리오 Agent, 검증 Agent 협업
4. **인사이트/액션 제안**: 핵심 인사이트, 근본 원인, 실행 액션 도출
5. **보고서 자동화**: Word/PPT/GEXF 그래프 메모리 다운로드

## 반영된 아키텍처

```text
사용자 인터페이스 레이어
  Streamlit 대시보드 / VS Code / 메신저 / Tableau 연동 확장 가능
        ↓
Orchestrator Agent
  자연어 파싱 → 업무 분해 → Agent 할당 → 결과 통합
        ↓
Multi-Agent Layer
  Search Agent / Data Analysis Agent / Scenario Agent / Validation Agent / Insight Agent / Reporting
        ↓
RAG + Data Pipeline
  내부 D2C 데이터, 지식베이스, 경쟁사 프로모션 데이터 검색
        ↓
Graph Memory & Reinforcement Engine
  노드 = 실제 업무 Activity
  링크 = 수행 순서/분기
  반복 성공 흐름은 weight 강화
        ↓
Output Layer
  일간/주간 리포트, PPT/Word, 인사이트 알림, 액션 아이템
```

## 핵심 기능

- 자연어 질문/요청 입력
- RAG 기반 데이터 탐색
- 멀티 Agent 분석 및 검증
- 핵심 인사이트 및 개선안 도출
- 템플릿 기반 Word/PPT 리포트 생성
- Agent 수행 업무를 그래프 메모리로 저장
- 동일/유사 업무 흐름의 노드/링크 weight 강화
- 강화된 업무 흐름을 다음 Agent 작업 추천에 재사용
- Streamlit 탭 기반 UX

## 폴더 구조

```text
app.py                         # Streamlit 5단계 탭 앱
run_cli.py                     # VS Code/터미널 실행용 CLI
requirements.txt
.env.example
.streamlit/secrets.toml.example
assets/d2c_agentic_ai_architecture.svg

data/
  sample_d2c_sales.csv
  competitor_promos.csv
  knowledge_base.md

src/
  agents.py                    # 검색/분석/시나리오/검증/인사이트 Agent
  graph_memory.py              # 노드/링크 강화 메모리
  llm.py                       # HF Router/OpenAI-compatible 호출 + Mock fallback
  orchestrator.py              # 단계별 실행 가능한 멀티 Agent 오케스트레이션
  rag.py                       # Local TF-IDF RAG
  report_generator.py          # Word/PPT 생성

scripts/validate.py
tests/test_smoke.py
```

## VS Code 로컬 실행

```bash
cd d2c_agentic_ai
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env
```

`.env`에 Hugging Face 토큰을 넣으면 실제 LLM 호출이 활성화됩니다. 토큰이 없으면 Mock LLM으로 전체 파이프라인을 검증할 수 있습니다.

```env
LLM_PROVIDER=hf_router
HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
HF_MODEL_ID=google/gemma-4-26B-A4B-it
HF_ROUTER_URL=https://router.huggingface.co/v1/chat/completions
APP_MODE=demo
```

CLI 실행:

```bash
python run_cli.py "최근 D2C 매출 하락 원인을 분석하고 다음 주 프로모션 액션을 제안해줘" --report
```

검증:

```bash
python scripts/validate.py
pytest -q
```

## Streamlit 실행

```bash
streamlit run app.py
```

브라우저에서 다음 순서로 진행합니다.

1. **질문/요청** 탭에서 자연어 질문 입력 후 `질문 분석/업무 분해`
2. **데이터검색** 탭에서 `RAG 검색 실행`
3. **분석/검증** 탭에서 `분석/검증 실행`
4. **인사이트/액션 제안** 탭에서 `인사이트/액션 생성`
5. **보고서 자동화** 탭에서 `보고서 생성`

사이드바의 `전체 워크플로우 실행`을 누르면 1~5단계를 한 번에 실행합니다.

## Streamlit Cloud Secrets

Streamlit Cloud의 Settings → Secrets에는 코드블록 표시 없이 아래 TOML만 붙여넣습니다.

```toml
LLM_PROVIDER = "hf_router"
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"
HF_MODEL_ID = "google/gemma-4-26B-A4B-it"
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
APP_MODE = "demo"
```

## 그래프 메모리 강화 방식

에이전트가 작업을 완료하면 실제 업무 Activity가 노드로 저장됩니다.

```text
RAG 데이터검색 → D2C KPI 분석 → 프로모션/경쟁 대응 시나리오 → 분석 검증 → 인사이트/액션 제안
```

동일한 순서가 반복 성공하면 링크 weight가 증가합니다. 다른 업무가 다음과 같이 수행되면:

```text
RAG 데이터검색 → D2C KPI 분석 → 경쟁사 가격 예측 → 분석 검증
```

공통 prefix인 `RAG 데이터검색 → D2C KPI 분석` 링크가 강화됩니다. 이후 신규 Agent 작업이 `RAG 데이터검색`으로 시작되면 `D2C KPI 분석`이 추천 경로로 올라옵니다.

## 운영 확장 포인트

- RAG: 현재 TF-IDF 로컬 RAG → Chroma, Qdrant, Weaviate, OpenSearch Vector로 교체
- 데이터: CSV → BigQuery, Snowflake, Databricks, PostgreSQL 연동
- Tableau: Tableau REST API/Embedding API를 통해 대시보드 context 전달
- KNOX Teams/메신저: Webhook adapter 추가
- LLMOps: trace 저장, prompt versioning, evaluation dataset, human feedback loop 추가
- 강화학습: 현재 graph weight 기반 reinforcement → reward model/trajectory optimization으로 확장
