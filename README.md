# D2C Agentic AI Brain - Company/Product + Market Event Edition

D2C 판매/마케팅 성과 분석, 공식 D2C 사이트/프로모션 수집, RAG 기반 데이터 탐색, 멀티 Agent 분석/검증, 인사이트/액션 제안, 보고서 자동화를 수행하는 AI Agent MVP입니다.

## 이번 수정사항

- 기본 데모 데이터에서 특정 실상품명(`Galaxy Watch` 등)을 제거하고 `Demo Product A/B`로 익명화했습니다.
- 사용자가 **회사명**을 직접 입력할 수 있습니다. 예: 삼성전자, 애플, Apple.
- 사용자가 **제품명**을 직접 입력할 수 있습니다. 예: iPhone, Galaxy S, TV.
- 사용자가 직접 D2C URL을 입력할 수 있습니다.
- 입력한 회사/제품 기준으로 D2C 후보 사이트를 확인하고, 프로모션/할인/쿠폰/이벤트/보상판매/런칭 키워드를 수집하는 탭을 추가했습니다.
- 보고서에 “기본 데이터는 익명 샘플이며 실제 회사/제품 성과로 단정하지 않는다”는 검증 문구를 포함했습니다.

## Streamlit 탭 구조

1. **질문/요청**: 자연어 질문, 회사명, 제품명 입력, 업무 분해, 그래프 메모리 추천 경로 확인
2. **D2C 사이트/프로모션 수집**: 회사/제품 기반 공식 D2C 후보 사이트 및 프로모션/마켓 이벤트 수집
3. **데이터검색**: RAG 기반 내부 지식/분석 기준 검색, D2C 성과 데이터 시각화
4. **분석/검증**: Market Event Agent, Search Agent, KPI Analysis Agent, Scenario Agent, Validation Agent 협업
5. **인사이트/액션 제안**: 핵심 인사이트, 근본 원인, 실행 액션 도출
6. **보고서 자동화**: Word/PPT/GEXF 그래프 메모리 다운로드

## 폴더 구조

```text
app.py                         # Streamlit 6단계 탭 앱
run_cli.py                     # VS Code/터미널 실행용 CLI
requirements.txt
.env.example
.streamlit/secrets.toml.example
assets/d2c_agentic_ai_architecture.svg

data/
  sample_d2c_sales.csv          # Demo Product A/B 익명 샘플
  competitor_promos.csv
  knowledge_base.md

src/
  agents.py                     # 검색/시장 이벤트/분석/시나리오/검증/인사이트 Agent
  market_event_collector.py      # D2C 후보 사이트/프로모션 키워드 수집
  graph_memory.py                # 노드/링크 강화 메모리
  llm.py                        # HF Router/OpenAI-compatible 호출 + Mock fallback
  orchestrator.py                # 단계별 실행 가능한 멀티 Agent 오케스트레이션
  rag.py                        # Local TF-IDF RAG
  report_generator.py            # Word/PPT 생성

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
WEB_COLLECTION_TIMEOUT=10
MAX_PROMO_PAGES=8
```

CLI 실행 예시:

```bash
python run_cli.py "최근 D2C 매출과 ROAS를 분석하고 프로모션 액션을 제안해줘" --company "삼성전자" --product "Galaxy S" --url "https://www.samsung.com/sec/shop/" --report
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

1. **질문/요청** 탭에서 회사명/제품명/자연어 질문 입력 후 `질문 분석/업무 분해`
2. **D2C 사이트/프로모션 수집** 탭에서 `D2C 사이트/프로모션 수집 실행`
3. **데이터검색** 탭에서 `RAG 검색 실행`
4. **분석/검증** 탭에서 `분석/검증 실행`
5. **인사이트/액션 제안** 탭에서 `인사이트/액션 생성`
6. **보고서 자동화** 탭에서 `보고서 생성`

사이드바의 `전체 워크플로우 실행`을 누르면 전체 단계를 한 번에 실행합니다.

## Streamlit Cloud Secrets

Streamlit Cloud의 Settings → Secrets에는 코드블록 표시 없이 아래 TOML만 붙여넣습니다.

```toml
LLM_PROVIDER = "hf_router"
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"
HF_MODEL_ID = "google/gemma-4-26B-A4B-it"
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
APP_MODE = "demo"
WEB_COLLECTION_TIMEOUT = "10"
MAX_PROMO_PAGES = "8"
```

## 데이터 주의사항

기본 `sample_d2c_sales.csv`는 실제 회사/실제품 매출이 아닙니다. 실운영 분석을 하려면 아래 컬럼을 포함하는 CSV를 업로드하세요.

```text
date,channel,product,revenue,orders,visits,ad_spend,discount_rate,stockout_flag,region
```

사용자가 입력한 제품명이 업로드 CSV의 `product` 컬럼에 존재하면 해당 제품 기준으로 분석합니다. 존재하지 않으면 회사/제품명은 분석 컨텍스트로만 사용하고, 기본 샘플 성과를 실제 제품 성과로 단정하지 않도록 Validation Agent가 경고합니다.

## 운영 확장 포인트

- D2C 사이트 탐색: 현재는 공식 사이트 레지스트리, 수동 URL, 보수적 도메인 추정 기반입니다. 운영 배포에서는 승인된 Search API, 사내 크롤러, robots 정책을 적용하세요.
- RAG: 현재 TF-IDF 로컬 RAG → Chroma, Qdrant, Weaviate, OpenSearch Vector로 교체 가능
- 데이터: CSV → BigQuery, Snowflake, Databricks, PostgreSQL 연동 가능
- Tableau/KNOX Teams: Webhook adapter, Embedding API, 메시지 알림 Agent 추가 가능
- LLMOps: trace 저장, prompt versioning, evaluation dataset, human feedback loop 추가 가능
- 강화학습: 현재 graph weight 기반 reinforcement → reward model/trajectory optimization으로 확장 가능

## 데모 데이터/CSV 양식 탭

이번 버전은 Streamlit 상단에 `0. 데모 데이터/CSV 양식` 탭을 추가했습니다.

이 탭에서 다음 파일을 다운로드할 수 있습니다.

- `sample_d2c_sales.csv`: Demo Company / Demo Product A/B 기준의 익명 D2C Sales 샘플 데이터
- `template_d2c_sales.csv`: 실제 회사/제품 데이터를 입력하기 위한 최소 양식
- `sample_competitor_promos.csv`: 익명 경쟁사 프로모션 샘플 데이터
- `template_competitor_promos.csv`: 실제 경쟁사 프로모션 데이터를 입력하기 위한 최소 양식

실제 분석은 사이드바에서 위 양식에 맞춘 CSV를 업로드한 뒤 수행합니다. 회사명/제품명 필터는 업로드 CSV의 `company`, `product` 컬럼에 해당 값이 존재할 때만 적용됩니다.
