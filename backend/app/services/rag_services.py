"""SafeBite RAG Service — retrieves grounded excerpts from ChromaDB when available,
and falls back gracefully to profile-aware Gemini guidance in lightweight cloud deployments."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

import httpx

from app.config import get_settings

log = logging.getLogger("safebite.rag")

# Resolves to SafeBite/Rag
_RAG_DIR = Path(__file__).resolve().parents[3] / "Rag"
_CHROMA_DIR = _RAG_DIR / "chromaDB"
_COLLECTION_NAME = "safebite_knowledge"

_embedder = None
_collection = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        log.info("Loading SentenceTransformer all-MiniLM-L6-v2 for RAG...")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def _get_collection():
    global _collection
    if _collection is None:
        import chromadb

        if not _CHROMA_DIR.exists():
            raise FileNotFoundError(f"ChromaDB directory not found at {_CHROMA_DIR}")
        client = chromadb.PersistentClient(path=str(_CHROMA_DIR))
        _collection = client.get_collection(name=_COLLECTION_NAME)
    return _collection


def retrieve_chunks(
    question: str,
    top_k: int = 5,
    category: Literal["food_safety", "nutrition"] | None = None,
) -> list[dict[str, Any]]:
    col = _get_collection()
    where_filter = {"category": category} if category else None

    if where_filter:
        total = len(col.get(where=where_filter, include=[])["ids"])
    else:
        total = col.count()

    if total == 0:
        return []

    embedder = _get_embedder()
    query_vec = embedder.encode([question], convert_to_numpy=True, show_progress_bar=False)

    query_args: dict[str, Any] = {
        "query_embeddings": query_vec.tolist(),
        "n_results": min(top_k, total),
    }
    if where_filter:
        query_args["where"] = where_filter

    results = col.query(**query_args)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    chunks: list[dict[str, Any]] = []
    for text, meta, dist in zip(docs, metas, dists):
        chunks.append({
            "text": text,
            "source": meta.get("source", "Unknown"),
            "category": meta.get("category", "general"),
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
            "score": round(1.0 - float(dist), 3),
        })
    return chunks


def _generate_chat_answer(prompt: str, api_key: str) -> str:
    s = get_settings()
    primary = getattr(s, "GEMINI_ANALYSIS_MODEL", "") or s.GEMINI_MODEL
    secondary = s.GEMINI_MODEL if s.GEMINI_MODEL and s.GEMINI_MODEL != primary else None
    models = [m for m in (primary, secondary) if m]

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": 1024,
        },
    }

    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            try:
                r = httpx.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=body,
                    timeout=25,
                )
                if r.status_code in (429, 503) and attempt == 0:
                    log.warning("RAG Gemini (%s) hit %s, retrying...", model, r.status_code)
                    time.sleep(1.5)
                    continue
                if not r.is_success:
                    log.error("RAG Gemini error (%s) on %s: %s", r.status_code, model, r.text)
                    r.raise_for_status()
                cand = r.json().get("candidates", [{}])[0]
                parts = cand.get("content", {}).get("parts", [])
                text = " ".join(p.get("text", "").strip() for p in parts if isinstance(p, dict)).strip()
                if text:
                    return text
            except Exception as e:
                log.warning("RAG Gemini attempt failed (%s): %s", model, e)
                break

    return "I'm having trouble reaching the AI assistant right now. Please try again in a few seconds."


def ask_knowledge_base(
    question: str,
    profile: dict | None = None,
    category: Literal["food_safety", "nutrition"] | None = None,
    history: list[dict[str, str]] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Retrieves relevant PDF chunks from ChromaDB if installed, then generates a personalized response via Gemini."""
    s = get_settings()

    try:
        chunks = retrieve_chunks(question=question, top_k=top_k, category=category)
    except Exception as e:
        log.info("Vector knowledge base unavailable (%s); using direct Gemini dietary assistant mode.", e)
        chunks = []

    seen_sources: set[tuple] = set()
    sources: list[dict[str, Any]] = []
    context_blocks: list[str] = []

    for idx, c in enumerate(chunks, 1):
        context_blocks.append(
            f"[Excerpt {idx} | Source: {c['source']} | Category: {c['category']} | "
            f"Pages: {c['page_start']}-{c['page_end']}]\n{c['text']}"
        )
        key = (c["source"], c["category"], c["page_start"], c["page_end"])
        if key not in seen_sources:
            seen_sources.add(key)
            sources.append({
                "source": c["source"],
                "category": c["category"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
            })

    context_text = (
        "\n\n".join(context_blocks)
        if context_blocks
        else "Answer using established food-safety and nutrition principles tailored to the user's dietary profile."
    )

    history_text = ""
    if history:
        recent = history[-6:]
        history_text = (
            "Recent conversation:\n"
            + "\n".join(
                f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
                for m in recent
            )
            + "\n\n"
        )

    profile_text = ""
    if profile:
        profile_text = (
            f"User Dietary Profile: allergies={profile.get('allergies')}, "
            f"intolerances={profile.get('intolerances')}, "
            f"diet={profile.get('dietary_preferences')}, "
            f"health_conditions={profile.get('health_conditions')}, "
            f"goals={profile.get('goals')}\n\n"
        )

    prompt = (
        "You are SafeBite's Food Safety & Nutrition Assistant. Answer the user's question clearly, accurately, "
        "and concisely using any retrieved FSSAI / nutrition reference excerpts below and the user's dietary profile.\n"
        "Formatting & Style Rules:\n"
        "- Start with a brief 1-2 sentence overview tailored to the user's dietary profile.\n"
        "- Organize key points under clean section headers (using ### Section Title) and concise bullet points (using - **Label:** explanation).\n"
        "- Do NOT repeat PDF filenames or page numbers in parentheses after every bullet—sources are shown separately in the UI when available.\n"
        "- Do NOT mention internal system details like 'local vector store' or 'ChromaDB'.\n"
        "- Never provide a medical diagnosis.\n\n"
        f"{profile_text}"
        f"{history_text}"
        f"Reference Context:\n{context_text}\n\n"
        f"User Question: {question}"
    )

    if not s.OCR_API_KEY:
        return {
            "answer": "Gemini API key is not configured, but here are the matching excerpts from your documents.",
            "sources": sources,
            "chunks": chunks,
        }

    answer = _generate_chat_answer(prompt, s.OCR_API_KEY.strip())
    return {
        "answer": answer,
        "sources": sources,
        "chunks": chunks,
    }