from __future__ import annotations

import json
from typing import Iterable, Dict, Any

import requests

from .config import settings


class LLMClient:
    """Small OpenAI-compatible chat client for HF Router, with deterministic fallback."""

    def __init__(self):
        self.provider = settings.llm_provider
        self.token = settings.hf_token
        self.model = settings.hf_model_id
        self.url = settings.hf_router_url

    def available(self) -> bool:
        return self.provider == "hf_router" and bool(self.token)

    def chat(self, messages: Iterable[Dict[str, str]], temperature: float = 0.2) -> str:
        messages = list(messages)
        if not self.available():
            return self._mock_response(messages)

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 900,
        }
        try:
            resp = requests.post(self.url, headers=headers, data=json.dumps(payload), timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            return self._mock_response(messages) + f"\n\n[LLM fallback: {type(exc).__name__}]"

    @staticmethod
    def _mock_response(messages: list[Dict[str, str]]) -> str:
        user = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        return (
            "데모 LLM 응답: 제공된 데이터와 규칙 기반 분석을 우선 사용했습니다. "
            "운영 환경에서는 HF_TOKEN을 설정하면 Gemma 계열 모델을 통해 자연어 요약이 고도화됩니다.\n\n"
            f"요청 요약: {user[:500]}"
        )
