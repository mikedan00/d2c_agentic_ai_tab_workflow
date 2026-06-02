from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RUNTIME_DIR = ROOT_DIR / "runtime"
RUNTIME_DIR.mkdir(exist_ok=True)


def _get_secret(name: str, default: str = "") -> str:
    """Read from env first; if Streamlit is running, read st.secrets as fallback."""
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st  # type: ignore
        return str(st.secrets.get(name, default))
    except Exception:
        return default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = _get_secret("LLM_PROVIDER", "mock")
    hf_token: str = _get_secret("HF_TOKEN", "")
    hf_model_id: str = _get_secret("HF_MODEL_ID", "google/gemma-4-26B-A4B-it")
    hf_router_url: str = _get_secret("HF_ROUTER_URL", "https://router.huggingface.co/v1/chat/completions")
    app_mode: str = _get_secret("APP_MODE", "demo")
    web_collection_timeout: int = int(_get_secret("WEB_COLLECTION_TIMEOUT", "10") or "10")
    max_promo_pages: int = int(_get_secret("MAX_PROMO_PAGES", "8") or "8")


settings = Settings()
