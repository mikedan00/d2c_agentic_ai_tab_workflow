
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote_plus, urlparse

import requests
from bs4 import BeautifulSoup

from .config import settings

PROMO_KEYWORDS = [
    "promotion", "promo", "sale", "offer", "discount", "deal", "bundle", "coupon", "trade-in", "event", "launch", "pre-order",
    "프로모션", "이벤트", "할인", "특가", "쿠폰", "혜택", "사은품", "번들", "보상판매", "예약", "런칭", "기획전",
]

KNOWN_D2C_SITES: dict[str, list[str]] = {
    "삼성전자": ["https://www.samsung.com/sec/", "https://www.samsung.com/sec/shop/"],
    "삼성": ["https://www.samsung.com/sec/", "https://www.samsung.com/sec/shop/"],
    "samsung": ["https://www.samsung.com/sec/", "https://www.samsung.com/us/shop/"],
    "samsung electronics": ["https://www.samsung.com/sec/", "https://www.samsung.com/us/shop/"],
    "애플": ["https://www.apple.com/kr/shop", "https://www.apple.com/shop"],
    "apple": ["https://www.apple.com/kr/shop", "https://www.apple.com/shop"],
}


@dataclass
class PromoFinding:
    url: str
    title: str
    matched_keywords: list[str] = field(default_factory=list)
    snippets: list[str] = field(default_factory=list)
    status: str = "ok"


@dataclass
class MarketEventReport:
    company: str
    product: str
    candidate_sites: list[str]
    findings: list[PromoFinding]
    summary: str
    confidence: float
    evidence: list[str]


def _normalize_company(company: str) -> str:
    return re.sub(r"\s+", " ", (company or "").strip()).lower()


def _dedupe_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        if not url:
            continue
        if not url.startswith("http"):
            url = "https://" + url.lstrip("/")
        parsed = urlparse(url)
        key = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _guess_company_sites(company: str) -> list[str]:
    name = _normalize_company(company)
    if not name:
        return []
    known = KNOWN_D2C_SITES.get(name, [])
    ascii_name = re.sub(r"[^a-z0-9]", "", name)
    guessed = []
    if ascii_name:
        guessed.extend([
            f"https://www.{ascii_name}.com/",
            f"https://www.{ascii_name}.com/shop",
            f"https://shop.{ascii_name}.com/",
        ])
    return _dedupe_urls(known + guessed)


def discover_d2c_sites(company: str, product: str = "", manual_urls: list[str] | None = None) -> list[str]:
    """Discover candidate D2C sites without requiring a paid Search API.

    The function combines three layers:
    1. user-provided URLs,
    2. a small official-site registry for common brands,
    3. conservative domain guesses.

    This is intentionally conservative. In production, replace or augment it with
    SerpAPI, Bing Web Search, Google Programmable Search, or an approved crawler.
    """
    urls: list[str] = list(manual_urls or [])
    urls.extend(_guess_company_sites(company))
    return _dedupe_urls(urls)[: settings.max_promo_pages]


def _visible_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    title = (soup.title.string or "").strip() if soup.title else ""
    text = re.sub(r"\s+", " ", soup.get_text(" ")).strip()
    return title, text


def _keyword_snippets(text: str, keywords: list[str], window: int = 90) -> list[str]:
    lower = text.lower()
    snippets: list[str] = []
    for kw in keywords:
        idx = lower.find(kw.lower())
        if idx >= 0:
            start = max(0, idx - window)
            end = min(len(text), idx + len(kw) + window)
            snippets.append(text[start:end].strip())
    return snippets[:5]


def collect_market_events(company: str, product: str = "", manual_urls: list[str] | None = None) -> MarketEventReport:
    candidate_sites = discover_d2c_sites(company, product, manual_urls)
    keywords = PROMO_KEYWORDS + ([product] if product else [])
    findings: list[PromoFinding] = []
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 D2C-Agentic-AI/1.0 (+https://streamlit.io)",
        "Accept-Language": "ko,en;q=0.8",
    })

    for url in candidate_sites[: settings.max_promo_pages]:
        try:
            resp = session.get(url, timeout=settings.web_collection_timeout, allow_redirects=True)
            content_type = resp.headers.get("content-type", "")
            if resp.status_code >= 400:
                findings.append(PromoFinding(url=url, title="", status=f"http_{resp.status_code}"))
                continue
            if "html" not in content_type and resp.text.count("<") < 5:
                findings.append(PromoFinding(url=url, title="", status="non_html_or_empty"))
                continue
            title, text = _visible_text(resp.text[:2_000_000])
            matched = [kw for kw in keywords if kw and kw.lower() in text.lower()]
            snippets = _keyword_snippets(text, matched)
            findings.append(PromoFinding(url=resp.url, title=title, matched_keywords=matched[:12], snippets=snippets, status="ok"))
        except Exception as exc:
            findings.append(PromoFinding(url=url, title="", status=f"error:{type(exc).__name__}"))

    active = [f for f in findings if f.matched_keywords]
    if not candidate_sites:
        summary = "회사명 또는 수동 URL이 없어 D2C 후보 사이트를 찾지 못했습니다."
        confidence = 0.2
    elif active:
        summary = f"{company} 관련 후보 D2C 사이트 {len(candidate_sites)}개 중 {len(active)}개에서 프로모션/이벤트 키워드를 감지했습니다."
        confidence = 0.68
    else:
        summary = f"{company} 관련 후보 D2C 사이트 {len(candidate_sites)}개를 확인했지만 명확한 프로모션 키워드는 감지되지 않았습니다."
        confidence = 0.45

    evidence = [f"{f.url} / status={f.status} / keywords={', '.join(f.matched_keywords[:5])}" for f in findings]
    return MarketEventReport(company=company, product=product, candidate_sites=candidate_sites, findings=findings, summary=summary, confidence=confidence, evidence=evidence)
