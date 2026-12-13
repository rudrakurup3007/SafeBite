"""Gemini intelligence layer that analyzes deterministic RiskEngine and DietPatternEngine outputs.
Never overrides critical allergy rules or diagnoses; falls back silently if API key is missing or rate-limited."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Any

import httpx

from app.config import get_settings

log = logging.getLogger("safebite.ai")

_DIET_CACHE: dict[str, str] = {}
_MAX_CACHE_ENTRIES = 64


def _post_gemini(model: str, api_key: str, prompt: str, max_tokens: int, use_search: bool) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": max(max_tokens, 1024),
        },
    }
    if use_search:
        body["tools"] = [{"google_search": {}}]

    r: httpx.Response | None = None
    for attempt in range(2):
        r = httpx.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=body,
            timeout=25,
        )
        if r.status_code in (429, 503) and attempt == 0:
            log.warning("Gemini analysis (%s) hit %s, retrying...", model, r.status_code)
            time.sleep(1.5)
            continue
        if not r.is_success:
            log.error("Gemini analysis error (%s) on %s (search=%s): %s", r.status_code, model, use_search, r.text)
            r.raise_for_status()
        break

    assert r is not None
    data = r.json()
    cand = data.get("candidates", [{}])[0]
    parts = cand.get("content", {}).get("parts", [])
    text = " ".join(p.get("text", "").strip() for p in parts if isinstance(p, dict)).strip()
    if not text:
        return {}

    grounding = cand.get("groundingMetadata", {})
    sources = [
        {
            "title": chunk.get("web", {}).get("title", ""),
            "url": chunk.get("web", {}).get("uri", ""),
        }
        for chunk in grounding.get("groundingChunks", [])
        if chunk.get("web", {}).get("uri")
    ][:3]
    return {"text": text, "sources": sources}


def _call_gemini(prompt: str, max_tokens: int = 260, use_search: bool = False) -> dict[str, Any] | None:
    s = get_settings()
    if s.APP_ENV == "test" or not s.OCR_API_KEY:
        return None

    api_key = s.OCR_API_KEY.strip()
    primary = getattr(s, "GEMINI_ANALYSIS_MODEL", "") or s.GEMINI_MODEL
    secondary = s.GEMINI_MODEL if s.GEMINI_MODEL and s.GEMINI_MODEL != primary else None

    attempts: list[tuple[str, bool]] = [(primary, use_search)]
    if use_search:
        attempts.append((primary, False))
    if secondary:
        attempts.append((secondary, False))

    for model, search_flag in attempts:
        try:
            res = _post_gemini(model, api_key, prompt, max_tokens, search_flag)
            if res.get("text"):
                return res
        except Exception as e:
            log.warning("Gemini analysis attempt failed (%s, search=%s): %s", model, search_flag, e)

    return None


def analyze_risk_output(
    food_name: str,
    profile: dict,
    risk_level: str,
    conflicts: list[dict],
    unrecognized: list[str],
    nutrition: dict,
    alternatives: list[dict],
) -> str | None:
    """Produces a concise, personalized takeaway from the deterministic RiskEngine output."""
    alt_names = [a.get("name") for a in alternatives if a.get("name")]
    use_search = False  # Ignore unrecognized tokens for search grounding to avoid extra API credits
    prompt = (
        "You are SafeBite's dietary assistant. Analyze these rule-engine results for a user and write "
        "2-3 concise, practical plain-text sentences (no markdown bullets, no medical diagnosis, never say '100% safe').\n"
        f"Food: {food_name}\n"
        f"User Profile: allergies={profile.get('allergies')}, intolerances={profile.get('intolerances')}, "
        f"diet={profile.get('dietary_preferences')}, health_conditions={profile.get('health_conditions')}, "
        f"goals={profile.get('goals')}\n"
        f"Rule Engine Risk Level: {risk_level}\n"
        f"Detected Conflicts: {conflicts}\n"
        f"Unrecognized Ingredients: {unrecognized}\n"
        f"Nutrition per serving: {nutrition}\n"
        f"Suggested Alternatives: {alt_names}\n"
        "Explain what stands out for this user's goals/conditions, briefly clarify any unrecognized ingredients/INS codes "
        "from general knowledge if helpful, and mention a practical takeaway."
    )
    res = _call_gemini(prompt, max_tokens=260, use_search=use_search)
    return res["text"] if res else None


def evaluate_unknown_with_llm_search(
    food_name: str,
    ingredients: list[str],
    unrecognized: list[str],
    nutrition: dict,
    profile: dict,
) -> dict[str, Any] | None:
    """Standalone LLM + Google Search Grounding fallback when deterministic rules don't cover a food/ingredient."""
    prompt = (
        "You are SafeBite's food-safety research engine. Some ingredients or foods had no local rule match. "
        "Use Google Search to verify unfamiliar ingredients, INS/E-numbers, hidden allergens, and health impacts "
        "for this user's profile, then return ONLY a valid JSON object (no markdown fences):\n"
        "{\n"
        '  "advisory_risk": "safe" | "caution" | "avoid",\n'
        '  "summary": "2-3 concise plain-text sentences explaining the verdict for this user",\n'
        '  "unknown_ingredients_explained": [\n'
        '    {"name": "ingredient", "what_it_is": "brief plain-English explanation", "profile_flag": "safe | caution | avoid"}\n'
        "  ]\n"
        "}\n\n"
        f"Food: {food_name}\n"
        f"All Ingredients: {ingredients}\n"
        f"Unrecognized Ingredients (no local rule): {unrecognized}\n"
        f"Nutrition per 100g: {nutrition}\n"
        f"User Profile: allergies={profile.get('allergies')}, intolerances={profile.get('intolerances')}, "
        f"diet={profile.get('dietary_preferences')}, health_conditions={profile.get('health_conditions')}, "
        f"goals={profile.get('goals')}\n"
        "Rules: Be conservative with allergies/intolerances. Never give a medical diagnosis or claim '100% safe'."
    )
    res = _call_gemini(prompt, max_tokens=512, use_search=True)
    if not res:
        return None

    try:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", res["text"].strip())
        parsed = json.loads(cleaned)
        if parsed.get("advisory_risk") not in ("safe", "caution", "avoid"):
            parsed["advisory_risk"] = "caution"
        parsed["sources"] = res.get("sources", [])
        return parsed
    except Exception as e:
        log.warning("Failed to parse LLM search JSON fallback: %s", e)
        return None


def analyze_diet_pattern(window: int, profile: dict, pattern_result: dict) -> str | None:
    """Produces a personalized coaching insight from DietPatternEngine metrics, alerts, and goals."""
    if pattern_result.get("status") == "insufficient":
        return None

    metrics_summary = [
        {
            "metric": m["label"],
            "value": m["value"],
            "unit": m["unit"],
            "status": m["classification"],
            "attention": m["attention"],
        }
        for m in pattern_result.get("metrics", [])
    ]

    cache_payload = json.dumps(
        {
            "window": window,
            "profile": profile,
            "status": pattern_result.get("status"),
            "logged_days": pattern_result.get("logged_days"),
            "metrics": metrics_summary,
            "alerts": pattern_result.get("alerts"),
            "goals": pattern_result.get("goal_progress"),
        },
        sort_keys=True,
        default=str,
    )
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()
    if cache_key in _DIET_CACHE:
        return _DIET_CACHE[cache_key]

    prompt = (
        f"You are SafeBite's nutrition pattern analyst. Review this user's {window}-day deterministic food log metrics "
        "and write a clear, encouraging 2-3 sentence insight (plain text only, no bullet points, no medical diagnosis).\n"
        f"User Profile: {profile}\n"
        f"Data Status: {pattern_result.get('status')} ({pattern_result.get('logged_days')} of {window} days logged)\n"
        f"Metrics: {metrics_summary}\n"
        f"Alerts: {pattern_result.get('alerts')}\n"
        f"Goal Progress: {pattern_result.get('goal_progress')}\n"
        "Highlight the strongest positive trend or goal progress first, then give one actionable meal-habit tip "
        "tailored to their dietary preferences."
    )
    res = _call_gemini(prompt, max_tokens=260, use_search=False)
    result = res["text"] if res else None
    if result:
        if len(_DIET_CACHE) >= _MAX_CACHE_ENTRIES:
            _DIET_CACHE.pop(next(iter(_DIET_CACHE)))
        _DIET_CACHE[cache_key] = result
    return result