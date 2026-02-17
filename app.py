# app.py (TOUT-EN-UN) — Forecasting pipeline
# (question → scout(:online) → job builder → Hyperbrowser → selector → judge/repair → final(JSON) → S6 formatter(TXT))
#
# Patch added (URL anti-hallucination):
# - Deterministic URL allowlist enforcement AFTER S5 and AFTER S6
# - Optional deterministic fallback if S6 leaks unallowed URLs
# - S6 prompt hardened: never rewrite URLs; use verbatim from final_json
#
# Dependencies: streamlit, requests
# Run:
#   python3 -m pip install streamlit requests
#   streamlit run app.py
#
# Secrets (recommended): .streamlit/secrets.toml
#   OPENROUTER_API_KEY="..."
#   HYPERBROWSER_API_KEY="..."

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
import streamlit as st


# ----------------------------
# Defaults / Endpoints
# ----------------------------
DEFAULT_HB_BASE = "https://api.hyperbrowser.ai"
HB_SEARCH_PATH = "/api/web/search"
HB_FETCH_PATH = "/api/web/fetch"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_OR_MODEL = "openai/gpt-5.2-chat"
METACULUS_CREDIBLE_SOURCES_URL = "https://www.metaculus.com/faq/#definitions"


# ----------------------------
# Domain policy (hard)
# ----------------------------
# Hard-avoid: press/news domains for RESOLUTION (filtered BEFORE selector).
PRESS_DOMAINS = [
    "reuters.com",
    "bloomberg.com",
    "ft.com",
    "wsj.com",
    "nytimes.com",
    "washingtonpost.com",
    "economist.com",
    "apnews.com",
    "theguardian.com",
    "bbc.co.uk",
    "bbc.com",
    "cnbc.com",
    "forbes.com",
    "businessinsider.com",
    "marketwatch.com",
    "investing.com",
    "yahoo.com",
    "finance.yahoo.com",
    "seekingalpha.com",
    "substack.com",
    "medium.com",
]

# Boost anchors you explicitly want
BOOST_DOMAINS = [
    "tradingeconomics.com",
    "wikipedia.org",
    "ncei.noaa.gov",
    "noaa.gov",
]

# Useful for selecting canonical pages (extra boost on top of hint-words)
CANONICAL_GOV_LIKE_TLDS = [".gov", ".gouv.fr", ".int", ".eu"]


def _domain_match(domain: str, pat: str) -> bool:
    domain = (domain or "").lower().strip()
    pat = (pat or "").lower().strip()
    if not domain or not pat:
        return False
    return domain == pat or domain.endswith("." + pat)


def is_press_domain(domain: str) -> bool:
    d = (domain or "").lower().strip()
    return any(_domain_match(d, p) for p in PRESS_DOMAINS)


def is_boost_domain(domain: str) -> bool:
    d = (domain or "").lower().strip()
    return any(_domain_match(d, b) for b in BOOST_DOMAINS)


def is_govlike(domain: str) -> bool:
    d = (domain or "").lower().strip()
    return any(d.endswith(tld) for tld in CANONICAL_GOV_LIKE_TLDS)


# ----------------------------
# Helpers
# ----------------------------
def _raise_for_bad(resp: requests.Response, context: str) -> None:
    if resp.ok:
        return
    try:
        payload = resp.json()
    except Exception:
        payload = resp.text
    raise RuntimeError(f"{context} (HTTP {resp.status_code}): {payload}")


def _domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc.split(":")[0]
    except Exception:
        return ""


def _normalize_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    try:
        p = urlparse(url)
        return p._replace(fragment="").geturl()
    except Exception:
        return url


def _get_secret_or_input(secret_name: str, ui_value: str) -> str:
    try:
        v = st.secrets.get(secret_name, "")
        if isinstance(v, str) and v.strip():
            return v.strip()
    except Exception:
        pass
    return (ui_value or "").strip()


def _truncate(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[TRUNCATED]"


def _extract_json_best_effort(s: str) -> Optional[Any]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass

    s2 = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        return json.loads(s2)
    except Exception:
        pass

    m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return None
    return None


def _dedup_by_url(items: List[Dict[str, Any]], max_n: int) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for it in items:
        u = _normalize_url(it.get("url", ""))
        if not u or u in seen:
            continue
        seen.add(u)
        it["url"] = u
        out.append(it)
        if len(out) >= max_n:
            break
    return out


def parse_topics_input(raw: str) -> List[str]:
    """
    Accepts:
      - one topic per line
      - OR JSON list: ["topic A", "topic B"]
    Strips bullets like "- ", "* ", "1) ", etc.
    """
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw.lstrip().startswith("["):
        try:
            arr = json.loads(raw)
            if isinstance(arr, list):
                out = []
                for x in arr:
                    if isinstance(x, str) and x.strip():
                        out.append(x.strip())
                return out
        except Exception:
            pass

    out: List[str] = []
    for line in raw.splitlines():
        s = (line or "").strip()
        if not s:
            continue
        s = re.sub(r"^\s*(?:[-*•]+|\d+[.)]|[a-zA-Z][.)])\s+", "", s).strip()
        if s:
            out.append(s)
    return out


def _json_download(data_obj: Any) -> str:
    return json.dumps(data_obj, ensure_ascii=False, indent=2)


def ensure_online_model(model: str) -> str:
    m = (model or "").strip()
    if not m:
        return m
    if ":online" in m:
        return m
    return m + ":online"


def clean_filters(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Hyperbrowser rejects nulls in filters.* (expects strings/lists, not null).
    Remove keys with None/""/[]/{} recursively.
    """
    if not isinstance(filters, dict):
        return None

    out: Dict[str, Any] = {}
    for k, v in filters.items():
        if v is None:
            continue

        if isinstance(v, str):
            v2 = v.strip()
            if not v2:
                continue
            out[k] = v2
            continue

        if isinstance(v, list):
            v2 = []
            for x in v:
                if x is None:
                    continue
                if isinstance(x, str):
                    xs = x.strip()
                    if xs:
                        v2.append(xs)
                else:
                    v2.append(x)
            if not v2:
                continue
            out[k] = v2
            continue

        if isinstance(v, dict):
            v2 = clean_filters(v)
            if v2:
                out[k] = v2
            continue

        out[k] = v

    return out or None


_WS_RE = re.compile(r"\s+")


def sanitize_hb_query_and_filters(
    query: str,
    filters: Optional[Dict[str, Any]],
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Hyperbrowser constraint:
      - filters.intitle / filters.inurl / filters.site must NOT contain whitespace.

    Strategy:
      - If intitle/inurl has whitespace: move to query as quoted phrase, drop the key.
      - If site has whitespace: keep only first token.
      - Always run clean_filters() to strip nulls/empties.
    """
    q = (query or "").strip()
    f = clean_filters(filters)

    if not f:
        return q, None

    for key in ("intitle", "inurl"):
        v = f.get(key)
        if isinstance(v, str) and _WS_RE.search(v):
            phrase = v.strip().strip('"').strip("'")
            if phrase:
                q = f'{q} "{phrase}"'.strip()
            f.pop(key, None)

    v = f.get("site")
    if isinstance(v, str) and _WS_RE.search(v):
        f["site"] = _WS_RE.split(v.strip())[0]

    f = clean_filters(f)
    return q, f


# ----------------------------
# Topic-type heuristics (Election / Developing-country econ)
# ----------------------------
ELECTION_HINTS = [
    "election",
    "presidential",
    "parliamentary",
    "runoff",
    "run-off",
    "by-election",
    "byelection",
    "referendum",
    "ballot",
    "vote share",
]
ECON_HINTS = [
    "cpi",
    "inflation",
    "gdp",
    "unemployment",
    "policy rate",
    "interest rate",
    "exchange rate",
    "fx",
    "current account",
    "pmi",
    "retail sales",
]
ADVANCED_GEOS = {
    "united states",
    "usa",
    "u.s.",
    "canada",
    "united kingdom",
    "uk",
    "germany",
    "france",
    "italy",
    "spain",
    "netherlands",
    "belgium",
    "austria",
    "switzerland",
    "norway",
    "sweden",
    "denmark",
    "finland",
    "ireland",
    "japan",
    "south korea",
    "korea",
    "australia",
    "new zealand",
    "singapore",
    "hong kong",
    "taiwan",
    "israel",
    "iceland",
    "euro area",
    "european union",
    "eu",
}


def _q_text_blob(q: Dict[str, Any]) -> str:
    md = q.get("metric_definition") or {}
    parts = [
        q.get("title", ""),
        q.get("question", ""),
        str(md.get("metric_name", "")),
        str(md.get("geography", "")),
        str(md.get("series_hint", "")),
    ]
    return " ".join([p for p in parts if isinstance(p, str)]).lower()


def is_election_question(question_json: Dict[str, Any]) -> bool:
    t = _q_text_blob(question_json)
    return any(h in t for h in ELECTION_HINTS)


def is_econ_question(question_json: Dict[str, Any]) -> bool:
    t = _q_text_blob(question_json)
    return any(h in t for h in ECON_HINTS)


def is_developing_country_econ(question_json: Dict[str, Any]) -> bool:
    if not is_econ_question(question_json):
        return False
    md = question_json.get("metric_definition") or {}
    geo = (md.get("geography") or "").strip().lower()
    if not geo:
        return False
    if geo in ("global", "world", "worldwide", "international"):
        return False
    # Practical heuristic: treat as developing if not clearly advanced
    return not any(a in geo for a in ADVANCED_GEOS)


def special_directives(question_json: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "election_primary_wikipedia": is_election_question(question_json),
        "developing_country_econ_primary_tradingeconomics": is_developing_country_econ(question_json),
        "credible_sources_policy_url": METACULUS_CREDIBLE_SOURCES_URL,
    }


# ----------------------------
# Hyperbrowser Web API
# ----------------------------
def hb_search_oriented(
    hb_base: str,
    hb_key: str,
    query: str,
    num_results: int,
    max_age_seconds: Optional[int] = None,
    filters: Optional[Dict[str, Any]] = None,
    page: Optional[int] = None,
    location: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    url = hb_base.rstrip("/") + HB_SEARCH_PATH
    headers = {"x-api-key": hb_key, "Content-Type": "application/json"}

    body: Dict[str, Any] = {"query": query, "numResults": int(num_results)}
    if page is not None:
        body["page"] = int(page)
    if max_age_seconds is not None:
        body["maxAgeSeconds"] = int(max_age_seconds)
    if location:
        body["location"] = location

    filters_clean = clean_filters(filters)
    if filters_clean:
        body["filters"] = filters_clean

    resp = requests.post(url, headers=headers, json=body, timeout=60)
    _raise_for_bad(resp, "Hyperbrowser search failed")
    payload = resp.json()

    results: List[Any] = []
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            results = data["results"]
        elif isinstance(payload.get("results"), list):
            results = payload["results"]
        elif isinstance(data, dict) and isinstance(data.get("items"), list):
            results = data["items"]
        elif isinstance(payload.get("items"), list):
            results = payload["items"]
    elif isinstance(payload, list):
        results = payload

    hits: List[Dict[str, Any]] = []
    for r in results:
        if not isinstance(r, dict):
            continue
        u = r.get("url") or r.get("link") or r.get("href")
        if not u:
            continue
        title = r.get("title") or r.get("name") or str(u)
        snippet = r.get("description") or r.get("snippet") or r.get("summary") or ""
        hits.append(
            {
                "url": str(u),
                "title": str(title),
                "snippet": str(snippet),
                "domain": _domain(str(u)),
                "raw": r,
            }
        )
    return hits, (payload if isinstance(payload, dict) else {"raw": payload})


def hb_fetch_markdown(
    hb_base: str,
    hb_key: str,
    target_url: str,
    stealth: str,
) -> Tuple[str, Dict[str, Any]]:
    url = hb_base.rstrip("/") + HB_FETCH_PATH
    headers = {"x-api-key": hb_key, "Content-Type": "application/json"}
    body = {
        "url": target_url,
        "stealth": stealth,  # none/auto/ultra
        "outputs": {"formats": ["markdown", "links"]},
    }
    resp = requests.post(url, headers=headers, json=body, timeout=120)
    _raise_for_bad(resp, "Hyperbrowser fetch failed")
    payload = resp.json()
    md = ""
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict):
            md = data.get("markdown") or ""
    return md, payload


# ----------------------------
# OpenRouter (HTTP)
# ----------------------------
def or_chat(
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    referer: Optional[str],
    title: Optional[str],
) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title

    body = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }

    resp = requests.post(OPENROUTER_CHAT_URL, headers=headers, json=body, timeout=180)
    _raise_for_bad(resp, "OpenRouter chat failed")
    return resp.json()


def or_content(payload: Dict[str, Any]) -> str:
    try:
        return payload["choices"][0]["message"]["content"] or ""
    except Exception:
        return json.dumps(payload, ensure_ascii=False, indent=2)


# ----------------------------
# Inter-stage JSON shaper (optional)
# ----------------------------
def _get_required_schema_from_messages(messages: List[Dict[str, str]]) -> Optional[Any]:
    try:
        user_payload = json.loads(messages[-1]["content"])
        sch = user_payload.get("required_json_schema")
        return sch
    except Exception:
        return None


def _has_path(obj: Any, path: str) -> bool:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False
    return True


JSON_SHAPER_SYSTEM = (
    "You are a strict JSON shaper.\n"
    "Convert the provided RAW text into VALID JSON matching the required_json_schema.\n"
    "Rules:\n"
    "- Output JSON only. No prose. No markdown.\n"
    "- Do NOT invent facts, URLs, metrics, numbers, or dates.\n"
    "- Only use information explicitly present in the raw text.\n"
    "- If a field is missing or uncertain, use empty string/empty list, or omit optional keys.\n"
    "- If the schema contains 'warnings', always include it as a list describing uncertainties.\n"
)


def ensure_stage_json(
    *,
    stage_name: str,
    raw_text: str,
    messages_for_schema: List[Dict[str, str]],
    must_have_paths: List[str],
    use_shaper: bool,
    shaper_model: str,
    shaper_max_tokens: int,
    or_key: str,
    temperature: float,
    referer: Optional[str],
    x_title: Optional[str],
) -> Any:
    obj = _extract_json_best_effort(raw_text)
    if obj is not None and all(_has_path(obj, p) for p in must_have_paths):
        return obj

    if not use_shaper:
        raise RuntimeError(f"{stage_name}: output is not valid JSON (and JSON shaper is disabled).")

    required_schema = _get_required_schema_from_messages(messages_for_schema)
    user = {
        "stage": stage_name,
        "required_json_schema": required_schema,
        "raw_text": raw_text,
    }

    fmt_payload = or_chat(
        api_key=or_key,
        model=shaper_model,
        messages=[
            {"role": "system", "content": JSON_SHAPER_SYSTEM},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ],
        temperature=max(0.0, float(temperature) - 0.15),
        max_tokens=int(shaper_max_tokens),
        referer=referer.strip() or None,
        title=(x_title.strip() + f" / {stage_name} JSON shaper") if (x_title and x_title.strip()) else None,
    )
    fmt_text = or_content(fmt_payload)
    obj2 = _extract_json_best_effort(fmt_text)

    if obj2 is None or not all(_has_path(obj2, p) for p in must_have_paths):
        raise RuntimeError(f"{stage_name}: JSON shaper could not produce valid JSON meeting required fields.")
    return obj2


# ----------------------------
# Quality gates / Scoring
# ----------------------------
def flag_pdf(url: str) -> bool:
    return (url or "").lower().strip().endswith(".pdf")


def extract_years_from_text(s: str) -> List[int]:
    years = []
    for m in re.findall(r"(19\d{2}|20\d{2})", s or ""):
        try:
            years.append(int(m))
        except Exception:
            pass
    return years


ARCHIVE_HINTS = [
    "archive",
    "archived",
    "historical",
    "history",
    "past",
    "previous",
    "legacy",
    "old",
    "press-release-20",
    "newsroom/20",
    "annual-report-20",
]

CANON_HINTS = [
    "dataset",
    "data",
    "series",
    "time-series",
    "table",
    "api",
    "download",
    "methodology",
    "definitions",
    "release-calendar",
    "calendar",
    "statistics",
]


def resolution_quality_score(
    hit: Dict[str, Any],
    avoid_pdfs: bool,
    recency_year_floor: Optional[int],
    prefer_wikipedia: bool,
    prefer_tradingeconomics: bool,
) -> Tuple[float, List[str]]:
    url = hit.get("url", "")
    dom = (hit.get("domain", "") or "").lower()
    title = (hit.get("title") or "").lower()
    snip = (hit.get("snippet") or "").lower()
    text = f"{dom} {title} {snip} {url.lower()}"

    score = 0.0
    why: List[str] = []

    if is_press_domain(dom):
        score -= 120
        why.append("Domaine presse/news (bloqué pour résolution)")

    if is_boost_domain(dom):
        score += 18
        why.append("Domaine boost (tradingeconomics/wikipedia/noaa)")

    # Hard preferences
    if prefer_wikipedia and _domain_match(dom, "wikipedia.org"):
        score += 55
        why.append("Préférence forte: élection → Wikipedia primary")

    if prefer_tradingeconomics and _domain_match(dom, "tradingeconomics.com"):
        score += 35
        why.append("Préférence: developing-country econ → Trading Economics primary")

    if any(h in text for h in CANON_HINTS):
        score += 14
        why.append("Indices page canonique (dataset/series/table/api/...)")

    if any(h in text for h in ARCHIVE_HINTS):
        score -= 14
        why.append("Indices archive/historical")

    if is_govlike(dom):
        score += 24
        why.append("Domaine gov/int/eu (fort)")

    if flag_pdf(url):
        if avoid_pdfs:
            score -= 45
            why.append("PDF pénalisé (avoid PDFs)")
        else:
            score += 3
            why.append("PDF (toléré)")

    if recency_year_floor is not None:
        years = extract_years_from_text(text)
        if years:
            min_y = min(years)
            if min_y < recency_year_floor:
                score -= 18
                why.append(f"Référence à année ancienne ({min_y} < {recency_year_floor})")

    if any(k in text for k in ["subscribe", "subscription", "paywall", "sign in", "login"]):
        score -= 10
        why.append("Risque paywall/accès")

    return score, why


# ----------------------------
# Tight prompts (staged pipeline)
# ----------------------------
def build_question_only_messages(topic: str, market: str, language: str) -> List[Dict[str, str]]:
    sys = (
        "You are a forecasting question editor (Metaculus/Manifold).\n"
        "Given a TOPIC, propose a mechanically-specifiable question skeleton.\n\n"
        "RULES:\n"
        "- Do NOT include URLs.\n"
        "- Be precise about metric, geography, frequency, units, and target month/quarter/year.\n"
        "- If the topic is underspecified, choose the MOST STANDARD official definition (state it).\n\n"
        "OUTPUT:\n"
        "- Your output may include brief notes, but it MUST contain exactly one JSON object matching required_json_schema.\n"
        "- Do NOT wrap JSON in markdown fences.\n"
    )
    user = {
        "market": market,
        "language": language,
        "topic": topic,
        "required_json_schema": {
            "question_type": "binary|numeric|multiple_choice",
            "title": "string",
            "question": "string",
            "resolve_by": "string (ISO date) or empty",
            "metric_definition": {
                "metric_name": "string",
                "unit": "string",
                "geography": "string",
                "frequency": "string (monthly/quarterly/annual/daily)",
                "series_hint": "string (e.g., CPI-U All items NSA; DGS10; etc.) or empty",
            },
            "resolution_criteria_skeleton": "string (NO URLs)",
            "fine_print_skeleton": "string (NO URLs)",
            "warnings": ["string"],
        },
    }
    return [{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_scout_messages(question_json: Dict[str, Any], market: str, language: str, max_age_seconds: Optional[int]) -> List[Dict[str, str]]:
    directives = special_directives(question_json)
    sys = (
        "You are a research scout.\n"
        "Goal: find likely CANONICAL resolution landing pages for the question (datasets/series/tables/APIs/methodology/release calendar).\n\n"
        "ACCESSIBILITY REQUIREMENT (CRITICAL):\n"
        "- ONLY include URLs that you have actually opened and confirmed are reachable NOW.\n"
        "- Acceptable: HTTP 200 OK, or a stable redirect that lands on a 200 OK page.\n"
        "- If you cannot confirm access, DO NOT output that deep link. Output the closest higher-level canonical landing page you can confirm exists.\n"
        "- Do NOT fabricate or “guess” URL paths/slugs.\n\n"
        "NON-NEGOTIABLE SOURCE POLICY:\n"
        "- Do NOT use press/news articles.\n"
        "- Prefer official sources (.gov/.int/.eu) and long-lived dataset pages.\n\n"
        "SPECIAL RULES:\n"
        "- If election_primary_wikipedia=true: include the most relevant Wikipedia election page as a TOP anchor.\n"
        "- If developing_country_econ_primary_tradingeconomics=true: include Trading Economics as TOP anchor if accessible, and also include the official national source as a backup anchor.\n\n"
        "OUTPUT:\n"
        "- Your output may include brief notes, but it MUST contain exactly one JSON object matching required_json_schema.\n"
        "- Do NOT wrap JSON in markdown fences.\n"
    )
    user = {
        "market": market,
        "language": language,
        "question_skeleton": question_json,
        "special_directives": directives,
        "preferences": {
            "max_age_seconds": max_age_seconds,
            "press_domains_blocked": PRESS_DOMAINS,
            "boost_domains": BOOST_DOMAINS,
        },
        "required_json_schema": {
            "anchors": [
                {
                    "url": "string (canonical landing page candidate)",
                    "anchor_type": "dataset|series|table|api|methodology|calendar|overview",
                    "why": "string",
                    "confidence_0_100": 0,
                    "notes": "string or empty",
                }
            ],
            "query_seeds": ["string (search query seeds)"],
            "must_include_domains": ["string (domains)"],
            "must_avoid_domains": ["string (domains)"],
            "series_ids_or_table_ids": ["string (when applicable, e.g., FRED DGS10; Eurostat table id; etc.)"],
            "warnings": ["string"],
        },
    }
    return [{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_job_builder_messages(
    question_json: Dict[str, Any],
    scout_json: Dict[str, Any],
    market: str,
    language: str,
    n_jobs: int,
    avoid_pdfs: bool,
    max_age_seconds: Optional[int],
) -> List[Dict[str, str]]:
    directives = special_directives(question_json)
    sys = (
        "You are a search-job builder for Hyperbrowser.\n"
        "Use the question skeleton + scout anchors to generate oriented web-search jobs to find the BEST canonical resolution source.\n\n"
        "ACCESS / NON-FABRICATION RULE:\n"
        "- Assume that any deep URL path you invent may be wrong. Prefer search jobs that DISCOVER existing pages instead of guessing slugs.\n"
        "- Bias queries toward stable landing pages (dataset/series/table/API/methodology/release calendar) that are likely to exist long-term.\n"
        "- Include query terms that surface official 'data' pages rather than one-off announcements.\n\n"
        "NON-NEGOTIABLE SOURCE POLICY:\n"
        "- Do NOT use press/news articles as RESOLUTION sources.\n"
        "- Prefer canonical landing pages: dataset/series/table/API/methodology/release calendar.\n\n"
        "SPECIAL RULES:\n"
        "- If election_primary_wikipedia=true: make sure at least one job targets Wikipedia election results pages.\n"
        "- If developing_country_econ_primary_tradingeconomics=true: make sure at least one job targets Trading Economics pages for the indicator and country.\n\n"
        "HYPERBROWSER CONSTRAINTS:\n"
        "- Do NOT output null values in filters; OMIT keys entirely if not used.\n"
        "- filters.intitle / filters.inurl / filters.site must be SINGLE TOKENS (no whitespace).\n"
        "  If you need multi-word phrases, put them in the query (quoted) or in boostTerms.\n\n"
        "OUTPUT:\n"
        "- Your output may include brief notes, but it MUST contain exactly one JSON object matching required_json_schema.\n"
        "- Do NOT wrap JSON in markdown fences.\n"
    )
    user = {
        "market": market,
        "language": language,
        "question_skeleton": question_json,
        "special_directives": directives,
        "scout": scout_json,
        "preferences": {
            "avoid_pdfs": avoid_pdfs,
            "max_age_seconds": max_age_seconds,
            "press_domains_blocked": PRESS_DOMAINS,
            "boost_domains": BOOST_DOMAINS,
        },
        "job_count": n_jobs,
        "required_json_schema": {
            "search_jobs": [
                {
                    "query": "string (resolution-oriented)",
                    "why": "string",
                    "maxAgeSeconds": "integer or omit",
                    "filters": {
                        "excludeTerms": ["strings"],
                        "boostTerms": ["strings"],
                        "intitle": "string (NO whitespace) or omit",
                        "inurl": "string (NO whitespace) or omit",
                        "site": "string (NO whitespace) or omit",
                    },
                }
            ],
            "warnings": ["string"],
        },
    }
    return [{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_selector_messages_v2(
    question_json: Dict[str, Any],
    scout_json: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    market: str,
    language: str,
) -> List[Dict[str, str]]:
    directives = special_directives(question_json)
    sys = (
        "You are a forecasting resolution editor.\n"
        "Select ONE best canonical resolution URL from candidates.\n\n"
        "HARD REJECTION (ACCESSIBILITY):\n"
        "- If fetch_error indicates HTTP 404 or 410 (or 'Not Found'/'Gone'), do NOT select that candidate.\n"
        "- If content/snippet clearly indicates '404', 'Page not found', 'Not Found', or similar, do NOT select it.\n"
        "- If a candidate looks like a guessed/deep slug with weak evidence, prefer a higher-level dataset landing page that is clearly real.\n\n"
        "NON-NEGOTIABLE SOURCE POLICY:\n"
        "- Do NOT select press/news articles as RESOLUTION sources.\n"
        "- Prefer dataset/series/table/API landing pages updated over time.\n"
        "- Avoid one-off PDFs, archived pages, and old-year pages unless no better alternative exists.\n"
        "- Use ONLY provided snippet/content; do not invent.\n\n"
        "SPECIAL RULES:\n"
        "- If election_primary_wikipedia=true: Wikipedia election page should be selected as PRIMARY if a relevant candidate exists.\n"
        "- If developing_country_econ_primary_tradingeconomics=true: prefer Trading Economics as PRIMARY if accessible; include official source as backup.\n"
        "- If the question is too general / canonical page is ambiguous, set use_credible_sources_policy=true.\n\n"
        "OUTPUT:\n"
        "- Your output may include brief notes, but it MUST contain exactly one JSON object matching required_json_schema.\n"
        "- Do NOT wrap JSON in markdown fences.\n"
    )
    user = {
        "market": market,
        "language": language,
        "question_skeleton": question_json,
        "special_directives": directives,
        "scout": scout_json,
        "candidates": [
            {
                "url": c.get("url", ""),
                "domain": c.get("domain", ""),
                "title": c.get("title", ""),
                "snippet": c.get("snippet", ""),
                "content": c.get("content", ""),
                "flags": c.get("flags", {}),
                "quality_score": c.get("quality_score", None),
                "quality_why": c.get("quality_why", []),
                "fetch_error": c.get("fetch_error", ""),
            }
            for c in candidates
        ],
        "required_json_schema": {
            "best": {
                "url": "string",
                "why_canonical": "string",
                "access_risk": "low|medium|high",
                "confidence_0_100": 0,
                "how_to_locate_metric": "string (table/series/field if visible)",
                "if_pdf_explain_why_no_canonical": "string or empty",
            },
            "backups": [{"url": "string", "why_backup": "string"}],
            "use_credible_sources_policy": False,
            "warnings": ["string"],
        },
    }
    return [{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_judge_messages(
    question_json: Dict[str, Any],
    scout_json: Dict[str, Any],
    selection_json: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    market: str,
    language: str,
    max_repair_jobs: int,
) -> List[Dict[str, str]]:
    directives = special_directives(question_json)
    sys = (
        "You are a strict judge/critic for a forecasting resolution pipeline.\n"
        "Task: validate that the selected URL is truly canonical AND matches the required metric.\n\n"
        "ACCESSIBILITY CHECK (MANDATORY):\n"
        "- If current_selection.best.url has fetch_error suggesting HTTP 404/410 (or 'Not Found'/'Gone'), status MUST be 'repair'.\n"
        "- If the selected page content suggests it is missing/not found, status MUST be 'repair'.\n"
        "- Prefer a clearly-existing higher-level canonical landing page over a fragile deep link.\n\n"
        "If mismatch / weak evidence:\n"
        "- Return status='repair' and propose NEW Hyperbrowser search_jobs that are more targeted.\n"
        "- Do NOT use press/news.\n"
        "- Follow Hyperbrowser filter constraints (no nulls, no whitespace in intitle/inurl/site).\n\n"
        "SPECIAL RULES:\n"
        "- If election_primary_wikipedia=true: if selection is not Wikipedia but Wikipedia candidate exists, prefer Wikipedia.\n"
        "- If developing_country_econ_primary_tradingeconomics=true: prefer Trading Economics as PRIMARY if accessible; official as backup.\n"
        "- If the question is too general / canonical page is ambiguous, set use_credible_sources_policy=true.\n\n"
        "If good:\n"
        "- Return status='ok' and optionally suggest small improvements (warnings).\n\n"
        "OUTPUT:\n"
        "- Your output may include brief notes, but it MUST contain exactly one JSON object matching required_json_schema.\n"
        "- Do NOT wrap JSON in markdown fences.\n"
    )
    user = {
        "market": market,
        "language": language,
        "question_skeleton": question_json,
        "special_directives": directives,
        "scout": scout_json,
        "current_selection": selection_json,
        "candidates": [
            {
                "url": c.get("url", ""),
                "domain": c.get("domain", ""),
                "title": c.get("title", ""),
                "snippet": c.get("snippet", ""),
                "content": c.get("content", ""),
                "flags": c.get("flags", {}),
                "quality_score": c.get("quality_score", None),
                "quality_why": c.get("quality_why", []),
                "fetch_error": c.get("fetch_error", ""),
            }
            for c in candidates
        ],
        "constraints": {
            "press_domains_blocked": PRESS_DOMAINS,
            "boost_domains": BOOST_DOMAINS,
        },
        "max_repair_jobs": max_repair_jobs,
        "required_json_schema": {
            "status": "ok|repair",
            "why": "string",
            "mismatch_signals": ["string"],
            "use_credible_sources_policy": False,
            "repair_search_jobs": [
                {
                    "query": "string",
                    "why": "string",
                    "maxAgeSeconds": "integer or omit",
                    "filters": {
                        "excludeTerms": ["strings"],
                        "boostTerms": ["strings"],
                        "intitle": "string (NO whitespace) or omit",
                        "inurl": "string (NO whitespace) or omit",
                        "site": "string (NO whitespace) or omit",
                    },
                }
            ],
            "suggested_best_url_override": "string or empty",
            "warnings": ["string"],
        },
    }
    return [{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_final_editor_messages_v2(
    question_json: Dict[str, Any],
    scout_json: Dict[str, Any],
    selection_json: Dict[str, Any],
    market: str,
    language: str,
    use_credible_sources_policy: bool,
) -> List[Dict[str, str]]:
    directives = special_directives(question_json)
    sys = (
        "You are a forecasting question editor for Metaculus/Manifold.\n"
        "Output final question package:\n"
        "- title, question_type, question, resolve_by\n"
        "- description (1 short paragraph)\n"
        "- options (ONLY if question_type is multiple_choice)\n"
        "- resolution_criteria (must include BEST URL)\n"
        "- fine_print (include fallback URL if any; mention revision/availability tie-break)\n\n"
        "URL INTEGRITY (CRITICAL):\n"
        "- Use the selected BEST URL verbatim. Do NOT 'improve' it by guessing a deeper path.\n"
        "- If the best URL is likely to be fragile, keep it but add a backup URL from selection.backups (if present) in Fine Print.\n"
        "- Do NOT output any URL that is not in selected_source.best.url or selected_source.backups[].url.\n\n"
        "CRITICAL:\n"
        "- Mechanically checkable resolution criteria.\n"
        "- Do not use press/news for resolution.\n"
        "- Specify tie-break: use the value visible on the resolve-by date OR first release; pick ONE.\n\n"
        "SPECIAL RULES:\n"
        "- If election_primary_wikipedia=true: Wikipedia election page must be the PRIMARY source in Resolution Criteria if possible.\n"
        "- If developing_country_econ_primary_tradingeconomics=true: prefer Trading Economics as PRIMARY if accessible; include official source as a backup candidate.\n"
        "- If use_credible_sources_policy=true: include the sentence 'If disputes are plausible, resolve using credible sources per https://www.metaculus.com/faq/#definitions' in Fine Print.\n\n"
        "OUTPUT:\n"
        "- Your output may include brief notes, but it MUST contain exactly one JSON object matching required_json_schema.\n"
        "- Do NOT wrap JSON in markdown fences.\n"
    )
    user = {
        "market": market,
        "language": language,
        "question_skeleton": question_json,
        "special_directives": directives,
        "scout": scout_json,
        "selected_source": selection_json,
        "use_credible_sources_policy": bool(use_credible_sources_policy),
        "required_json_schema": {
            "title": "string",
            "question_type": "binary|numeric|multiple_choice",
            "question": "string",
            "resolve_by": "string (ISO date) or empty",
            "description": "string",
            "options": ["string"],
            "resolution_criteria": "string (MUST include best url)",
            "fine_print": "string",
            "resolution_sources": ["url strings"],
            "use_credible_sources_policy": False,
            "warnings": ["string"],
        },
    }
    return [{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


# ----------------------------
# S6 Formatter (TXT, no-JSON)
# ----------------------------
def iso_to_month_day_year(iso_date: str) -> str:
    """
    Convert 'YYYY-MM-DD' -> 'Month D, YYYY' (e.g., 2026-05-01 -> May 1, 2026).
    If parsing fails, return the original string.
    """
    s = (iso_date or "").strip()
    if not s:
        return ""
    try:
        dt = datetime.strptime(s, "%Y-%m-%d")
        return dt.strftime("%B ") + str(dt.day) + dt.strftime(", %Y")
    except Exception:
        return s


S6_FORMATTER_SYSTEM = (
    "You are an expert forecasting editor.\n"
    "Your task is to REFORMAT (not reinvent) an already-correct forecasting question package.\n\n"
    "FORMAT RULES (STRICT):\n"
    "1) Output must be plain text only. No Markdown. No bullets. No tables. No bold.\n"
    "2) Use exactly these section headers, in order:\n"
    "   Title:\n"
    "   Type:\n"
    "   Question:\n"
    "   Resolution Criteria:\n"
    "   Fine Print:\n"
    "   Description:\n"
    "   Options: (ONLY if type is multiple_choice; single line; separated by ' | ')\n"
    "3) Type must be exactly one of: binary, numeric, multiple_choice.\n"
    "4) Write simple, direct English. Prefer short operational verbs.\n"
    "5) Use the bound wording 'before {ResolveTimeLong}' in Title and Question. Do not use window/start-date language.\n"
    "6) Title MUST include the resolution date in Month Day, Year form.\n"
    "7) Resolution Criteria must be complete sentences.\n"
    "   - binary: 'This question resolves to yes if ...' and clarify no-case if needed.\n"
    "   - numeric: 'This question resolves to the numeric value of ...'\n"
    "   - multiple_choice: 'This question resolves to the option ... if ...'\n"
    "8) The primary source URL must appear inside Resolution Criteria and must be a direct, accessible link.\n"
    "9) Do not add constraints not required for unambiguous resolution. Keep meaning and sources.\n"
    "10) Do not add a period at the end of URLs.\n"
    "11) URL INTEGRITY: Do NOT add, change, shorten, expand, or rewrite URLs. Use URLs exactly as provided in final_json.\n"
)


def build_s6_formatter_messages(
    final_json: Dict[str, Any],
    today_iso: str,
    resolve_time_iso: str,
) -> List[Dict[str, str]]:
    resolve_long = iso_to_month_day_year(resolve_time_iso)
    user = {
        "TodayISO": today_iso,
        "ResolveTimeISO": resolve_time_iso,
        "ResolveTimeLong": resolve_long,
        "final_json": final_json,
        "instruction": (
            "Reformat the provided final_json into the required plain-text sections. "
            "Do not output JSON. Do not use Markdown."
        ),
    }
    sys = S6_FORMATTER_SYSTEM.replace("{ResolveTimeLong}", resolve_long or resolve_time_iso or "")
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def looks_like_formatted_txt(s: str) -> bool:
    t = (s or "").strip()
    if not t:
        return False
    required = ["Title:", "Type:", "Question:", "Resolution Criteria:", "Fine Print:", "Description:"]
    return all(r in t for r in required)


def _strip_markdownish(txt: str) -> str:
    """
    Post-sanitize to enforce "plain text only" even if the formatter leaks markdown/bullets.
    Conservative: strip common markdown artifacts but keep content.
    """
    s = (txt or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = s.split("\n")

    out_lines: List[str] = []
    in_code = False
    for line in lines:
        raw = line

        if raw.strip().startswith("```"):
            in_code = not in_code
            continue

        raw = raw.replace("**", "").replace("__", "")
        raw = re.sub(r"^\s*>\s*", "", raw)
        raw = re.sub(r"^\s*(?:[-*•]+)\s+", "", raw)
        raw = re.sub(r"^\s*\d+\s*[.)]\s+", "", raw)

        out_lines.append(raw)

    s2 = "\n".join(out_lines).strip()

    def _fix_url_trailing_punct(m: re.Match) -> str:
        url = m.group(0)
        return url.rstrip(").,;:")

    s2 = re.sub(r"https?://[^\s]+", _fix_url_trailing_punct, s2)
    return s2.strip()


def _remove_options_if_not_mc(txt: str) -> str:
    t = (txt or "").strip()
    if not t:
        return t
    m = re.search(r"^Type:\s*(\w+)\s*$", t, flags=re.IGNORECASE | re.MULTILINE)
    qtype = (m.group(1).lower().strip() if m else "")
    if qtype and qtype != "multiple_choice":
        t2 = re.split(r"^Options:\s*", t, flags=re.IGNORECASE | re.MULTILINE)
        if len(t2) > 1:
            return t2[0].rstrip()
    return t


def deterministic_txt_fallback(final_json: Dict[str, Any], resolve_time_iso: str) -> str:
    """
    If the LLM formatter misbehaves, produce a minimal compliant text block from final_json.
    """
    resolve_long = iso_to_month_day_year(resolve_time_iso)
    title = (final_json.get("title") or "").strip()
    qtype = (final_json.get("question_type") or "").strip()
    question = (final_json.get("question") or "").strip()
    rc = (final_json.get("resolution_criteria") or "").strip()
    fp = (final_json.get("fine_print") or "").strip()
    desc = (final_json.get("description") or "").strip()
    options = final_json.get("options", [])

    out = []
    out.append(f"Title: {title}" if title else f"Title: Will this occur before {resolve_long}?")
    out.append(f"Type: {qtype or 'binary'}")
    out.append(f"Question: {question}" if question else f"Question: Will this occur before {resolve_long}?")
    out.append(f"Resolution Criteria: {rc}" if rc else "Resolution Criteria: This question resolves according to the primary source listed below.")
    out.append(f"Fine Print: {fp}" if fp else "Fine Print: If the primary source is unavailable, use the backup source if provided.")
    out.append(
        f"Description: {desc}"
        if desc
        else "Description: This question forecasts the stated outcome and is intended to be resolved mechanically using the specified public sources."
    )
    if (qtype or "").strip().lower() == "multiple_choice":
        if isinstance(options, list) and options:
            opts = " | ".join([str(x).strip() for x in options if str(x).strip()])
            if opts:
                out.append(f"Options: {opts}")

    txt = "\n".join(out).strip()
    txt = _strip_markdownish(txt)
    txt = _remove_options_if_not_mc(txt)
    return txt.strip()


def _merge_candidate_sources_into_fine_print(fp: str, urls: List[str]) -> str:
    fp2 = (fp or "").strip()
    clean: List[str] = []
    for u in urls:
        u2 = _normalize_url(str(u))
        if u2 and u2 not in clean:
            clean.append(u2)
    if not clean:
        return fp2

    # Avoid duplication if already present
    if any(u in fp2 for u in clean):
        return fp2

    blob = "; ".join(clean)
    if fp2 and not fp2.endswith((".", "!", "?")):
        fp2 += "."
    if fp2:
        fp2 += " "
    fp2 += f"Additional sources: {blob}"
    return fp2.strip()


def final_pass_before_txt(final_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Last deterministic pass before TXT:
      - Remove candidate source fields from the object sent to S6
      - Integrate them directly into fine_print (not as a separate section)
      - Keep only fields relevant for the TXT formatter
    """
    if not isinstance(final_obj, dict):
        return final_obj

    rc = (final_obj.get("resolution_criteria") or "").strip()
    fp = (final_obj.get("fine_print") or "").strip()

    # Accept both possible keys (legacy friendliness)
    cand_urls: List[str] = []
    if isinstance(final_obj.get("candidate_sources"), list):
        cand_urls += [str(u) for u in final_obj.get("candidate_sources", [])]
    if isinstance(final_obj.get("candidateSources"), list):
        cand_urls += [str(u) for u in final_obj.get("candidateSources", [])]

    # If resolution_sources exist, treat as candidates beyond RC/FP
    if isinstance(final_obj.get("resolution_sources"), list):
        for u in final_obj.get("resolution_sources", []):
            u2 = _normalize_url(str(u))
            if u2 and (u2 not in rc) and (u2 not in fp):
                cand_urls.append(u2)

    fp = _merge_candidate_sources_into_fine_print(fp, cand_urls)

    keep: Dict[str, Any] = {
        "title": final_obj.get("title", ""),
        "question_type": final_obj.get("question_type", ""),
        "question": final_obj.get("question", ""),
        "resolve_by": final_obj.get("resolve_by", ""),
        "resolution_criteria": rc,
        "fine_print": fp,
        "description": final_obj.get("description", ""),
        "options": final_obj.get("options", []),
    }
    if "use_credible_sources_policy" in final_obj:
        keep["use_credible_sources_policy"] = bool(final_obj.get("use_credible_sources_policy"))
    return keep


# ----------------------------
# URL anti-hallucination (deterministic allowlist)
# ----------------------------
_URL_RE = re.compile(r"https?://[^\s)>\"]+")


def extract_urls(text: str) -> List[str]:
    return [m.group(0).rstrip(").,;:") for m in _URL_RE.finditer(text or "")]


def build_allowed_urls(best_url: str, selection: Dict[str, Any], use_policy: bool) -> Tuple[str, set]:
    best_norm = _normalize_url(best_url)
    allowed = set()
    if best_norm:
        allowed.add(best_norm)

    for b in (selection.get("backups") or []):
        if isinstance(b, dict) and b.get("url"):
            u = _normalize_url(str(b["url"]))
            if u:
                allowed.add(u)

    if use_policy:
        allowed.add(_normalize_url(METACULUS_CREDIBLE_SOURCES_URL))

    return best_norm, allowed


def assert_no_unallowed_urls(texts: List[str], allowed: set) -> Tuple[bool, List[str]]:
    bad: List[str] = []
    for t in texts:
        for u in extract_urls(t):
            if _normalize_url(u) not in allowed:
                bad.append(u)
    return (len(bad) == 0, bad)


def _rewrite_text_urls_to_best(text: str, allowed: set, best_norm: str) -> str:
    if not text:
        return text
    if not allowed or not best_norm:
        return text

    urls = extract_urls(text)
    if not urls:
        return text

    out = text
    for u in urls:
        u_norm = _normalize_url(u)
        if u_norm not in allowed:
            out = out.replace(u, best_norm)
    return out


def enforce_url_allowlist_in_final(final_obj: Dict[str, Any], allowed: set, best_norm: str) -> Dict[str, Any]:
    """
    Deterministically enforce: no URL outside allowlist in resolution_criteria / fine_print / description.
    Strategy: replace any unallowed URL with best_norm (primary).
    Also clamp resolution_sources to allowlist.
    """
    if not isinstance(final_obj, dict):
        return final_obj
    if not allowed or not best_norm:
        return final_obj

    final_obj = dict(final_obj)
    final_obj["resolution_criteria"] = _rewrite_text_urls_to_best(final_obj.get("resolution_criteria", ""), allowed, best_norm)
    final_obj["fine_print"] = _rewrite_text_urls_to_best(final_obj.get("fine_print", ""), allowed, best_norm)
    final_obj["description"] = _rewrite_text_urls_to_best(final_obj.get("description", ""), allowed, best_norm)

    rs = final_obj.get("resolution_sources", [])
    if isinstance(rs, list):
        cleaned = []
        for x in rs:
            if isinstance(x, str):
                u = _normalize_url(x)
                if u and u in allowed and u not in cleaned:
                    cleaned.append(u)
        final_obj["resolution_sources"] = cleaned

    return final_obj


# ----------------------------
# Policies helper
# ----------------------------
def _ensure_policy_sentence(final_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure credible sources policy sentence/link appears when use_credible_sources_policy is true.
    Avoid trailing period on URL.
    """
    if not isinstance(final_obj, dict):
        return final_obj
    use_policy = bool(final_obj.get("use_credible_sources_policy"))
    if not use_policy:
        return final_obj

    sentence = f"If disputes are plausible, resolve using credible sources per {METACULUS_CREDIBLE_SOURCES_URL}"
    rc = (final_obj.get("resolution_criteria") or "")
    fp = (final_obj.get("fine_print") or "")

    already = (METACULUS_CREDIBLE_SOURCES_URL in rc) or (METACULUS_CREDIBLE_SOURCES_URL in fp)
    if already:
        return final_obj

    fp2 = fp.strip()
    if fp2 and not fp2.endswith((".", "!", "?")):
        fp2 += "."
    if fp2:
        fp2 += " "
    fp2 += sentence

    final_obj = dict(final_obj)
    final_obj["fine_print"] = fp2.strip()
    return final_obj


# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="Forecasting Canonical Source Builder", layout="wide")
st.title("🎯 Topic → Canonical resolution source (scout :online + judge/repair + TXT formatter)")

with st.sidebar:
    st.header("API keys")
    hb_key_ui = st.text_input("Hyperbrowser API key", type="password", value=os.getenv("HYPERBROWSER_API_KEY", ""))
    or_key_ui = st.text_input("OpenRouter API key", type="password", value=os.getenv("OPENROUTER_API_KEY", ""))

    hb_base = st.text_input("Hyperbrowser base URL", value=DEFAULT_HB_BASE)

    st.divider()
    st.header("Models (OpenRouter)")
    presets = [
        DEFAULT_OR_MODEL,
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "anthropic/claude-opus-4.6",
        "openrouter/auto",
    ]

    # Stages
    q_model = st.selectbox("S0 Question builder", presets, index=0)
    scout_model = st.selectbox("S1 Scout (forced :online)", presets, index=0)
    job_model = st.selectbox("S2 Job builder", presets, index=0)
    selector_model = st.selectbox("S4 Selector", presets, index=0)
    judge_model = st.selectbox("S4.5 Judge/Critic", presets, index=0)
    editor_model = st.selectbox("S5 Final editor", presets, index=0)

    q_override = st.text_input("Override S0 model", value="")
    scout_override = st.text_input("Override S1 model", value="")
    job_override = st.text_input("Override S2 model", value="")
    selector_override = st.text_input("Override S4 model", value="")
    judge_override = st.text_input("Override S4.5 model", value="")
    editor_override = st.text_input("Override S5 model", value="")

    st.divider()
    st.header("Inter-stage JSON shaping (recommended)")
    use_json_shaper = st.checkbox("Shape raw outputs into strict JSON before next stage", value=True)
    json_shaper_model = st.selectbox("JSON shaper model", presets, index=2)  # default gpt-4o-mini
    json_shaper_override = st.text_input("Override JSON shaper model", value="")
    json_shaper_max_tokens = st.slider("JSON shaper max tokens", 200, 1400, 700, 50)

    st.divider()
    st.header("S6 Formatter (TXT)")
    s6_formatter_model = st.selectbox("S6 Formatter model", presets, index=0)
    s6_formatter_override = st.text_input("Override S6 model", value="")
    st.caption("S6 outputs plain-text (no JSON) with strict section headers.")

    st.divider()
    st.header("Search orientation")
    recency = st.selectbox("Recency window", ["No limit", "30 days", "180 days", "365 days"], index=3)
    avoid_pdfs = st.checkbox("Avoid PDFs", value=True)

    jobs_n = st.slider("Jobs per topic (S2 output)", 3, 12, 7, 1)
    results_per_job = st.slider("Results per job", 3, 15, 7, 1)

    fetch_top_k = st.slider("Fetch top K pages (for selector/judge)", 0, 12, 5, 1)
    stealth = st.selectbox("Fetch stealth", ["none", "auto", "ultra"], index=1)
    max_chars_per_page = st.slider("Max chars per page", 2000, 14000, 7000, 500)

    st.divider()
    st.header("Judge / Repair loop")
    enable_repair = st.checkbox("Enable judge repair loop", value=True)
    max_repair_rounds = st.slider("Max repair rounds", 0, 3, 1, 1)
    max_repair_jobs = st.slider("Max repair jobs per round", 1, 8, 4, 1)

    st.divider()
    st.header("LLM params")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    max_tokens = st.slider("Max tokens", 400, 3200, 1300, 50)

    st.divider()
    debug = st.checkbox("Debug mode", value=False)
    referer = st.text_input("HTTP-Referer (optional)", value="")
    x_title = st.text_input("X-Title (optional)", value="Forecasting Canonical Source Builder")

    st.divider()
    st.header("Batch mode")
    continue_on_error = st.checkbox("Continue on error (batch)", value=True)
    show_per_topic_details = st.checkbox("Show per-topic details", value=True)

    st.divider()
    st.caption("Hard policy: press/news domains are filtered out for resolution.")


hb_key = _get_secret_or_input("HYPERBROWSER_API_KEY", hb_key_ui)
or_key = _get_secret_or_input("OPENROUTER_API_KEY", or_key_ui)

market = st.selectbox("Market", ["Metaculus", "Manifold", "Other"], index=0)
language = st.selectbox("Output language", ["English", "French"], index=0)

today_iso_ui = st.text_input("TodayISO (ISO date)", value=datetime.utcnow().date().isoformat())
resolve_time_ui = st.text_input("ResolveTime (ISO date, batch-level). Leave blank to use each question's resolve_by.", value="")

topics_raw = st.text_area(
    "Topics (one per line, or JSON list)",
    height=170,
    placeholder="Ex:\nUS CPI (All items) YoY in January 2027\nGlobal average atmospheric CO₂ at Mauna Loa (monthly mean) for March 2027",
)
run = st.button("Run pipeline (batch)", type="primary")

# Recency mapping
max_age_seconds: Optional[int] = None
if recency == "30 days":
    max_age_seconds = 30 * 24 * 3600
elif recency == "180 days":
    max_age_seconds = 180 * 24 * 3600
elif recency == "365 days":
    max_age_seconds = 365 * 24 * 3600

# Used for year-floor penalty
now_year = datetime.utcnow().year
recency_year_floor = None
if recency == "30 days":
    recency_year_floor = now_year
elif recency in ("180 days", "365 days"):
    recency_year_floor = now_year - 1

st.divider()


def hard_filter_press(hits: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    press_count = sum(1 for h in hits if is_press_domain(h.get("domain", "")))
    filtered = [h for h in hits if not is_press_domain(h.get("domain", ""))]
    return filtered, press_count


def run_hb_search_jobs(
    hb_base_url: str,
    hb_api_key: str,
    search_jobs: List[Dict[str, Any]],
    results_per_job_n: int,
    default_max_age: Optional[int],
    avoid_pdfs_local: bool,
    recency_floor: Optional[int],
    prefer_wikipedia: bool,
    prefer_tradingeconomics: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_hits: List[Dict[str, Any]] = []
    raw_search: List[Dict[str, Any]] = []

    for job in search_jobs:
        if not isinstance(job, dict):
            continue
        q = (job.get("query") or "").strip()
        if not q:
            continue

        job_max_age = job.get("maxAgeSeconds", None)
        if job_max_age is None:
            job_max_age = default_max_age

        job_filters = job.get("filters") if isinstance(job.get("filters"), dict) else None
        q2, job_filters2 = sanitize_hb_query_and_filters(q, job_filters)

        hits, raw = hb_search_oriented(
            hb_base=hb_base_url,
            hb_key=hb_api_key,
            query=q2,
            num_results=int(results_per_job_n),
            max_age_seconds=int(job_max_age) if job_max_age is not None else None,
            filters=job_filters2,
        )
        raw_search.append({"job": job, "sent_query": q2, "sent_filters": job_filters2, "raw": raw})

        for h in hits:
            dom = h.get("domain", "")
            flags = {
                "is_pdf": flag_pdf(h.get("url", "")),
                "is_press_domain": is_press_domain(dom),
                "is_boost_domain": is_boost_domain(dom),
            }
            s, why = resolution_quality_score(
                h,
                avoid_pdfs=avoid_pdfs_local,
                recency_year_floor=recency_floor,
                prefer_wikipedia=prefer_wikipedia,
                prefer_tradingeconomics=prefer_tradingeconomics,
            )
            all_hits.append(
                {
                    "query": q2,
                    "url": h.get("url", ""),
                    "title": h.get("title", ""),
                    "snippet": h.get("snippet", ""),
                    "domain": dom,
                    "flags": flags,
                    "quality_score": s,
                    "quality_why": why,
                }
            )

    all_hits = _dedup_by_url(all_hits, max_n=200)
    all_hits.sort(key=lambda x: float(x.get("quality_score", 0.0)), reverse=True)
    return all_hits, raw_search


def fetch_for_selector(
    hb_base_url: str,
    hb_api_key: str,
    hits: List[Dict[str, Any]],
    top_k: int,
    stealth_mode: str,
    max_chars: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    hits_for_selector: List[Dict[str, Any]] = []
    fetch_raw: List[Dict[str, Any]] = []

    k = int(top_k)
    if k <= 0:
        return [dict(h, content="") for h in hits[:25]], fetch_raw

    for h in hits[:k]:
        u = h["url"]
        try:
            md, raw = hb_fetch_markdown(hb_base_url, hb_api_key, u, stealth_mode)
            fetch_raw.append({"url": u, "raw": raw})
            h2 = dict(h)
            h2["content"] = _truncate((md or "").strip(), int(max_chars))
            hits_for_selector.append(h2)
        except Exception as e:
            h2 = dict(h)
            h2["content"] = ""
            h2["fetch_error"] = str(e)
            hits_for_selector.append(h2)

    return hits_for_selector, fetch_raw


if run:
    topics_list = parse_topics_input(topics_raw)

    if not topics_list:
        st.error("Provide at least one topic (one per line or JSON list).")
        st.stop()
    if not hb_key:
        st.error("Missing Hyperbrowser API key.")
        st.stop()
    if not or_key:
        st.error("Missing OpenRouter API key.")
        st.stop()

    # Resolve stage models (with overrides)
    model_s0 = (q_override.strip() or q_model).strip()
    model_s1 = ensure_online_model((scout_override.strip() or scout_model).strip())
    model_s2 = (job_override.strip() or job_model).strip()
    model_s4 = (selector_override.strip() or selector_model).strip()
    model_s45 = (judge_override.strip() or judge_model).strip()
    model_s5 = (editor_override.strip() or editor_model).strip()
    model_s6 = (s6_formatter_override.strip() or s6_formatter_model).strip()

    shaper_model = (json_shaper_override.strip() or json_shaper_model).strip()

    batch_results: List[Dict[str, Any]] = []
    finals_ok: List[Dict[str, Any]] = []

    total = len(topics_list)
    st.subheader(f"Batch run: {total} topic(s)")
    progress = st.progress(0)

    for idx, topic in enumerate(topics_list, start=1):
        progress.progress(int((idx - 1) / max(total, 1) * 100))
        topic = (topic or "").strip()

        topic_container = st.container()
        with topic_container:
            st.markdown(f"## {idx}/{total} — {topic}")

        try:
            # ----------------------------
            # S0) Question skeleton (no URLs)
            # ----------------------------
            q_msgs = build_question_only_messages(topic, market, language)
            with topic_container, st.spinner(f"S0 Question (OpenRouter: {model_s0}) …"):
                q_payload = or_chat(
                    api_key=or_key,
                    model=model_s0,
                    messages=q_msgs,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    referer=referer.strip() or None,
                    title=x_title.strip() or None,
                )
            q_text = or_content(q_payload)
            question = ensure_stage_json(
                stage_name="S0 Question",
                raw_text=q_text,
                messages_for_schema=q_msgs,
                must_have_paths=["title", "question_type", "question", "metric_definition.metric_name"],
                use_shaper=use_json_shaper,
                shaper_model=shaper_model,
                shaper_max_tokens=int(json_shaper_max_tokens),
                or_key=or_key,
                temperature=float(temperature),
                referer=referer.strip() or None,
                x_title=x_title.strip() or None,
            )
            if not isinstance(question, dict):
                raise RuntimeError("S0 did not return a JSON object.")

            directives = special_directives(question)
            prefer_wikipedia = bool(directives.get("election_primary_wikipedia"))
            prefer_te = bool(directives.get("developing_country_econ_primary_tradingeconomics"))

            if show_per_topic_details:
                with topic_container:
                    st.subheader("S0 Question skeleton")
                    st.json(question)
                    st.caption(f"Special directives: {directives}")

            # ----------------------------
            # S1) Scout anchors (:online enforced)
            # ----------------------------
            s_msgs = build_scout_messages(question, market, language, max_age_seconds)
            with topic_container, st.spinner(f"S1 Scout (:online) (OpenRouter: {model_s1}) …"):
                s_payload = or_chat(
                    api_key=or_key,
                    model=model_s1,
                    messages=s_msgs,
                    temperature=max(0.0, float(temperature) - 0.05),
                    max_tokens=min(int(max_tokens), 1800),
                    referer=referer.strip() or None,
                    title=x_title.strip() or None,
                )
            s_text = or_content(s_payload)
            scout = ensure_stage_json(
                stage_name="S1 Scout",
                raw_text=s_text,
                messages_for_schema=s_msgs,
                must_have_paths=["anchors"],
                use_shaper=use_json_shaper,
                shaper_model=shaper_model,
                shaper_max_tokens=int(json_shaper_max_tokens),
                or_key=or_key,
                temperature=float(temperature),
                referer=referer.strip() or None,
                x_title=x_title.strip() or None,
            )
            if not isinstance(scout, dict) or not isinstance(scout.get("anchors"), list):
                raise RuntimeError("S1 scout did not return valid JSON with anchors.")

            if show_per_topic_details:
                with topic_container:
                    st.subheader("S1 Scout anchors")
                    st.json(scout)

            # ----------------------------
            # S2) Job builder (Hyperbrowser-safe)
            # ----------------------------
            jb_msgs = build_job_builder_messages(question, scout, market, language, int(jobs_n), avoid_pdfs, max_age_seconds)
            with topic_container, st.spinner(f"S2 Job builder (OpenRouter: {model_s2}) …"):
                jb_payload = or_chat(
                    api_key=or_key,
                    model=model_s2,
                    messages=jb_msgs,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    referer=referer.strip() or None,
                    title=x_title.strip() or None,
                )
            jb_text = or_content(jb_payload)
            jobs_pkg = ensure_stage_json(
                stage_name="S2 Job builder",
                raw_text=jb_text,
                messages_for_schema=jb_msgs,
                must_have_paths=["search_jobs"],
                use_shaper=use_json_shaper,
                shaper_model=shaper_model,
                shaper_max_tokens=int(json_shaper_max_tokens),
                or_key=or_key,
                temperature=float(temperature),
                referer=referer.strip() or None,
                x_title=x_title.strip() or None,
            )
            if not isinstance(jobs_pkg, dict) or not isinstance(jobs_pkg.get("search_jobs"), list):
                raise RuntimeError("S2 job builder did not return valid JSON with search_jobs.")
            search_jobs = jobs_pkg["search_jobs"]

            if show_per_topic_details:
                with topic_container:
                    st.subheader("S2 Search jobs")
                    st.json(jobs_pkg)

            # ----------------------------
            # S3) Hyperbrowser search + scoring + press filter
            # ----------------------------
            with topic_container, st.spinner("S3 Hyperbrowser search …"):
                all_hits, raw_search = run_hb_search_jobs(
                    hb_base_url=hb_base,
                    hb_api_key=hb_key,
                    search_jobs=search_jobs,
                    results_per_job_n=int(results_per_job),
                    default_max_age=max_age_seconds,
                    avoid_pdfs_local=avoid_pdfs,
                    recency_floor=recency_year_floor,
                    prefer_wikipedia=prefer_wikipedia,
                    prefer_tradingeconomics=prefer_te,
                )

            if debug:
                with topic_container, st.expander("Debug: raw Hyperbrowser payloads (S3)"):
                    st.json(raw_search)

            if not all_hits:
                raise RuntimeError("No hits found in S3.")

            all_hits, press_count = hard_filter_press(all_hits)
            if not all_hits:
                raise RuntimeError("All candidates are press/news domains; cannot use them for resolution under current policy.")
            if press_count > 0:
                with topic_container:
                    st.warning(f"Filtered out {press_count} press/news candidates (policy: no press for resolution).")

            if show_per_topic_details:
                with topic_container:
                    st.subheader("Candidates (top 10 after scoring + press filter)")
                    for i, h in enumerate(all_hits[:10], start=1):
                        st.markdown(f"**{i}. [{h['title']}]({h['url']})**")
                        st.caption(f"{h.get('domain','')} | score={h.get('quality_score',0):.1f} | query: {h.get('query','')}")
                        if h.get("snippet"):
                            st.write(h["snippet"])

            # ----------------------------
            # S3b) Fetch top K (optional)
            # ----------------------------
            with topic_container, st.spinner(f"S3 Fetch top {int(fetch_top_k)} pages …"):
                hits_for_selector, fetch_raw = fetch_for_selector(
                    hb_base_url=hb_base,
                    hb_api_key=hb_key,
                    hits=all_hits,
                    top_k=int(fetch_top_k),
                    stealth_mode=stealth,
                    max_chars=int(max_chars_per_page),
                )

            if debug and fetch_raw:
                with topic_container, st.expander("Debug: raw fetch payloads (first 5)"):
                    st.json(fetch_raw[:5])

            # ----------------------------
            # S4) Selector
            # ----------------------------
            sel_msgs = build_selector_messages_v2(question, scout, hits_for_selector, market, language)
            with topic_container, st.spinner(f"S4 Selector (OpenRouter: {model_s4}) …"):
                sel_payload = or_chat(
                    api_key=or_key,
                    model=model_s4,
                    messages=sel_msgs,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    referer=referer.strip() or None,
                    title=x_title.strip() or None,
                )
            sel_text = or_content(sel_payload)
            selection = ensure_stage_json(
                stage_name="S4 Selector",
                raw_text=sel_text,
                messages_for_schema=sel_msgs,
                must_have_paths=["best.url"],
                use_shaper=use_json_shaper,
                shaper_model=shaper_model,
                shaper_max_tokens=int(json_shaper_max_tokens),
                or_key=or_key,
                temperature=float(temperature),
                referer=referer.strip() or None,
                x_title=x_title.strip() or None,
            )
            if not isinstance(selection, dict) or not isinstance(selection.get("best"), dict) or not selection["best"].get("url"):
                raise RuntimeError("S4 selector did not return valid JSON with best.url.")
            best_url = selection["best"]["url"]
            selection_policy = bool(selection.get("use_credible_sources_policy"))

            if show_per_topic_details:
                with topic_container:
                    st.subheader("S4 Selected best source")
                    st.json(selection)
                    st.markdown(f"**Best URL:** {best_url}")
                    st.markdown(f"[Open]({best_url})")

            # ----------------------------
            # S4.5) Judge + optional repair loop
            # ----------------------------
            judge_out = None
            repair_round = 0

            while True:
                j_msgs = build_judge_messages(question, scout, selection, hits_for_selector, market, language, int(max_repair_jobs))
                with topic_container, st.spinner(f"S4.5 Judge (OpenRouter: {model_s45}) …"):
                    j_payload = or_chat(
                        api_key=or_key,
                        model=model_s45,
                        messages=j_msgs,
                        temperature=max(0.0, float(temperature) - 0.1),
                        max_tokens=min(int(max_tokens), 1800),
                        referer=referer.strip() or None,
                        title=x_title.strip() or None,
                    )
                j_text = or_content(j_payload)
                judge_out = ensure_stage_json(
                    stage_name="S4.5 Judge",
                    raw_text=j_text,
                    messages_for_schema=j_msgs,
                    must_have_paths=["status", "why"],
                    use_shaper=use_json_shaper,
                    shaper_model=shaper_model,
                    shaper_max_tokens=int(json_shaper_max_tokens),
                    or_key=or_key,
                    temperature=float(temperature),
                    referer=referer.strip() or None,
                    x_title=x_title.strip() or None,
                )
                if not isinstance(judge_out, dict) or not judge_out.get("status"):
                    raise RuntimeError("S4.5 judge did not return valid JSON with status.")

                if show_per_topic_details:
                    with topic_container:
                        st.subheader("S4.5 Judge verdict")
                        st.json(judge_out)

                if not enable_repair:
                    break

                if judge_out.get("status") != "repair":
                    break

                if repair_round >= int(max_repair_rounds):
                    with topic_container:
                        st.warning("Repair requested but max repair rounds reached; proceeding with current selection.")
                    break

                repair_jobs = judge_out.get("repair_search_jobs", [])
                if not isinstance(repair_jobs, list) or not repair_jobs:
                    with topic_container:
                        st.warning("Repair requested but no repair_search_jobs provided; proceeding with current selection.")
                    break

                repair_round += 1
                with topic_container:
                    st.warning(f"Repair round {repair_round}: running judge-proposed search jobs …")

                with topic_container, st.spinner(f"Repair S3 search (round {repair_round}) …"):
                    repair_hits, repair_raw = run_hb_search_jobs(
                        hb_base_url=hb_base,
                        hb_api_key=hb_key,
                        search_jobs=repair_jobs,
                        results_per_job_n=int(results_per_job),
                        default_max_age=max_age_seconds,
                        avoid_pdfs_local=avoid_pdfs,
                        recency_floor=recency_year_floor,
                        prefer_wikipedia=prefer_wikipedia,
                        prefer_tradingeconomics=prefer_te,
                    )

                if debug:
                    with topic_container, st.expander(f"Debug: raw Hyperbrowser payloads (repair round {repair_round})"):
                        st.json(repair_raw)

                merged = all_hits + repair_hits
                merged = _dedup_by_url(merged, max_n=240)
                merged.sort(key=lambda x: float(x.get("quality_score", 0.0)), reverse=True)
                merged, press_count2 = hard_filter_press(merged)
                if press_count2 > 0:
                    with topic_container:
                        st.warning(f"(Repair) Filtered out {press_count2} press/news candidates.")

                if not merged:
                    with topic_container:
                        st.warning("(Repair) No non-press candidates after merging; proceeding with current selection.")
                    break

                all_hits = merged

                with topic_container, st.spinner(f"Repair S3 fetch (round {repair_round}) …"):
                    hits_for_selector, fetch_raw = fetch_for_selector(
                        hb_base_url=hb_base,
                        hb_api_key=hb_key,
                        hits=all_hits,
                        top_k=int(fetch_top_k),
                        stealth_mode=stealth,
                        max_chars=int(max_chars_per_page),
                    )

                sel_msgs = build_selector_messages_v2(question, scout, hits_for_selector, market, language)
                with topic_container, st.spinner(f"Repair S4 selector (round {repair_round}) …"):
                    sel_payload = or_chat(
                        api_key=or_key,
                        model=model_s4,
                        messages=sel_msgs,
                        temperature=float(temperature),
                        max_tokens=int(max_tokens),
                        referer=referer.strip() or None,
                        title=x_title.strip() or None,
                    )
                sel_text = or_content(sel_payload)
                selection = ensure_stage_json(
                    stage_name=f"S4 Selector (repair {repair_round})",
                    raw_text=sel_text,
                    messages_for_schema=sel_msgs,
                    must_have_paths=["best.url"],
                    use_shaper=use_json_shaper,
                    shaper_model=shaper_model,
                    shaper_max_tokens=int(json_shaper_max_tokens),
                    or_key=or_key,
                    temperature=float(temperature),
                    referer=referer.strip() or None,
                    x_title=x_title.strip() or None,
                )
                if not isinstance(selection, dict) or not isinstance(selection.get("best"), dict) or not selection["best"].get("url"):
                    with topic_container:
                        st.warning("(Repair) Selector failed on repaired candidates; proceeding with previous selection.")
                    break

                best_url = selection["best"]["url"]
                selection_policy = bool(selection.get("use_credible_sources_policy"))

                if show_per_topic_details:
                    with topic_container:
                        st.subheader(f"Repair S4 selection (round {repair_round})")
                        st.json(selection)
                        st.markdown(f"**Best URL:** {best_url}")
                        st.markdown(f"[Open]({best_url})")

            judge_policy = bool(judge_out.get("use_credible_sources_policy")) if isinstance(judge_out, dict) else False
            use_policy = bool(selection_policy or judge_policy)

            # Judge may suggest override; apply if safe (non-press)
            if isinstance(judge_out, dict):
                override_url = (judge_out.get("suggested_best_url_override") or "").strip()
                if override_url:
                    od = _domain(override_url)
                    if not is_press_domain(od):
                        selection = dict(selection)
                        selection["best"] = dict(selection.get("best", {}))
                        selection["best"]["url"] = override_url
                        best_url = override_url
                        with topic_container:
                            st.info(f"Judge override applied: {best_url}")

            # Attach policy flag into selection object for downstream clarity
            selection = dict(selection)
            selection["use_credible_sources_policy"] = bool(use_policy)

            # Build URL allowlist (best + backups + optional policy)
            best_norm, allowed_urls = build_allowed_urls(best_url, selection, use_policy)
            if not best_norm:
                raise RuntimeError("Best URL normalization failed (empty best_norm).")

            # ----------------------------
            # S5) Final editor (JSON)
            # ----------------------------
            f_msgs = build_final_editor_messages_v2(question, scout, selection, market, language, use_policy)
            with topic_container, st.spinner(f"S5 Final editor (OpenRouter: {model_s5}) …"):
                f_payload = or_chat(
                    api_key=or_key,
                    model=model_s5,
                    messages=f_msgs,
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    referer=referer.strip() or None,
                    title=x_title.strip() or None,
                )
            f_text = or_content(f_payload)
            final = ensure_stage_json(
                stage_name="S5 Final editor",
                raw_text=f_text,
                messages_for_schema=f_msgs,
                must_have_paths=["resolution_criteria", "title", "question_type", "question"],
                use_shaper=use_json_shaper,
                shaper_model=shaper_model,
                shaper_max_tokens=int(json_shaper_max_tokens),
                or_key=or_key,
                temperature=float(temperature),
                referer=referer.strip() or None,
                x_title=x_title.strip() or None,
            )
            if not isinstance(final, dict) or not final.get("resolution_criteria"):
                raise RuntimeError("S5 final editor did not return valid JSON with resolution_criteria.")

            # Enforce policy + URL allowlist deterministically
            final = dict(final)
            final["use_credible_sources_policy"] = bool(use_policy)
            final = _ensure_policy_sentence(final)

            # Ensure best_url is included in resolution_sources
            sources = final.get("resolution_sources", [])
            if not isinstance(sources, list):
                sources = []
            sources = [s for s in sources if isinstance(s, str) and s.strip()]
            if best_norm not in [_normalize_url(x) for x in sources]:
                sources = [best_norm] + sources
            final["resolution_sources"] = sources

            # Deterministic allowlist enforcement (S5)
            final = enforce_url_allowlist_in_final(final, allowed_urls, best_norm)
            ok_urls, bad_urls = assert_no_unallowed_urls(
                [final.get("resolution_criteria", ""), final.get("fine_print", ""), final.get("description", "")],
                allowed_urls,
            )
            if not ok_urls:
                raise RuntimeError(f"S5 produced unallowed URLs (post-enforcement should be impossible): {bad_urls}")

            with topic_container:
                st.subheader("✅ Final package (JSON)")
                st.json(final)

                st.subheader("Copy-paste (JSON-derived)")
                st.code(
                    "TITLE:\n"
                    + str(final.get("title", ""))
                    + "\n\nTYPE:\n"
                    + str(final.get("question_type", ""))
                    + "\n\nQUESTION:\n"
                    + str(final.get("question", ""))
                    + "\n\nRESOLVE BY:\n"
                    + str(final.get("resolve_by", ""))
                    + "\n\nDESCRIPTION:\n"
                    + str(final.get("description", ""))
                    + (
                        "\n\nOPTIONS:\n"
                        + " | ".join([str(x).strip() for x in (final.get("options") or []) if str(x).strip()])
                        if (str(final.get("question_type", "")).strip().lower() == "multiple_choice")
                        else ""
                    )
                    + "\n\nRESOLUTION CRITERIA:\n"
                    + str(final.get("resolution_criteria", ""))
                    + "\n\nFINE PRINT:\n"
                    + str(final.get("fine_print", ""))
                    + "\n\nSOURCES:\n"
                    + "\n".join([f"- {u}" for u in final.get("resolution_sources", [])])
                    + (
                        "\n\nWARNINGS:\n" + "\n".join([f"- {w}" for w in final.get("warnings", [])])
                        if isinstance(final.get("warnings"), list) and final.get("warnings")
                        else ""
                    ),
                    language="text",
                )

            # ----------------------------
            # S6) Formatter (TXT) + deterministic enforcement
            # ----------------------------
            today_iso = (today_iso_ui or "").strip() or datetime.utcnow().date().isoformat()
            resolve_time_iso = (resolve_time_ui or "").strip() or (final.get("resolve_by") or "").strip()
            final_for_txt = final_pass_before_txt(final)

            with topic_container, st.spinner(f"S6 Formatter (TXT) (OpenRouter: {model_s6}) …"):
                fmt_payload = or_chat(
                    api_key=or_key,
                    model=model_s6,
                    messages=build_s6_formatter_messages(final_for_txt, today_iso, resolve_time_iso),
                    temperature=max(0.0, float(temperature) - 0.05),
                    max_tokens=min(int(max_tokens), 1800),
                    referer=referer.strip() or None,
                    title=(x_title.strip() + " / S6 Formatter") if (x_title.strip()) else None,
                )

            fmt_text = (or_content(fmt_payload) or "").strip()
            fmt_text = _strip_markdownish(fmt_text)
            fmt_text = _remove_options_if_not_mc(fmt_text)

            if not looks_like_formatted_txt(fmt_text):
                fmt_text = deterministic_txt_fallback(final_for_txt, resolve_time_iso)

            # Deterministic URL allowlist enforcement (S6): if any bad URL appears, fallback deterministically
            ok_txt_urls, bad_txt_urls = assert_no_unallowed_urls([fmt_text], allowed_urls)
            if not ok_txt_urls:
                # Deterministic fallback (already uses enforced final_for_txt)
                fmt_text = deterministic_txt_fallback(final_for_txt, resolve_time_iso)
                fmt_text = _strip_markdownish(fmt_text)
                fmt_text = _remove_options_if_not_mc(fmt_text)

                ok2, bad2 = assert_no_unallowed_urls([fmt_text], allowed_urls)
                if not ok2:
                    raise RuntimeError(f"S6 produced unallowed URLs even after deterministic fallback: {bad2}")

                with topic_container:
                    st.warning(f"S6 leaked unallowed URLs; used deterministic fallback. Bad URLs were: {bad_txt_urls}")

            with topic_container:
                st.subheader("🧾 Final (TXT, publish-ready)")
                st.code(fmt_text, language="text")

            batch_results.append(
                {
                    "topic": topic,
                    "status": "ok",
                    "best_url": best_norm,
                    "final": final,
                    "formatted_txt": fmt_text,
                    "judge_status": (judge_out.get("status") if isinstance(judge_out, dict) else ""),
                    "repair_rounds_used": repair_round,
                    "use_credible_sources_policy": bool(use_policy),
                    "directives": directives,
                }
            )
            finals_ok.append(final)

            if debug:
                with topic_container, st.expander("Debug: raw OpenRouter payloads"):
                    st.json(
                        {
                            "S0": q_payload,
                            "S1": s_payload,
                            "S2": jb_payload,
                            "S4": sel_payload,
                            "S4.5": j_payload if "j_payload" in locals() else {},
                            "S5": f_payload,
                            "S6": fmt_payload,
                        }
                    )

        except Exception as e:
            with topic_container:
                st.error(f"Topic failed: {e}")

            batch_results.append({"topic": topic, "status": "error", "error": str(e)})

            if not continue_on_error:
                break

    progress.progress(100)

    st.divider()
    st.subheader("Batch summary")
    summary_rows = []
    for r in batch_results:
        row = {"topic": r.get("topic", ""), "status": r.get("status", "")}
        if r.get("status") == "ok":
            row["best_url"] = r.get("best_url", "")
            row["judge_status"] = r.get("judge_status", "")
            row["repair_rounds_used"] = r.get("repair_rounds_used", 0)
            row["use_policy"] = r.get("use_credible_sources_policy", False)
        else:
            row["error"] = r.get("error", "")
        summary_rows.append(row)
    st.dataframe(summary_rows, use_container_width=True)

    if finals_ok:
        st.download_button(
            "Download all final packages (JSON)",
            data=_json_download(finals_ok),
            file_name="final_packages.json",
            mime="application/json",
        )

    # Download all TXT (concatenated)
    all_txt = []
    for r in batch_results:
        if r.get("status") == "ok" and (r.get("formatted_txt") or "").strip():
            all_txt.append(r["formatted_txt"].strip())
            all_txt.append("\n" + "=" * 60 + "\n")
    all_txt_blob = "\n".join(all_txt).strip()

    if all_txt_blob:
        st.download_button(
            "Download all formatted questions (TXT)",
            data=all_txt_blob,
            file_name="final_questions.txt",
            mime="text/plain",
        )

