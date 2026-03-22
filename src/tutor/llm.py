from __future__ import annotations

import os
from typing import Any

from .costing import approx_tokens, estimate_cost_usd, prompt_bytes
from .models import UsageStats
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = (
    "You are an education tutor for Indian state-board students. "
    "Answer clearly, age-appropriately, and strictly from provided textbook context. "
    "If context is missing, say what is missing and give a best-effort explanation."
)



def build_prompt(question: str, context: str) -> str:
    return (
        "TEXTBOOK CONTEXT:\n"
        f"{context}\n\n"
        "STUDENT QUESTION:\n"
        f"{question}\n\n"
        "INSTRUCTIONS:\n"
        "1) Keep answer concise and curriculum-aligned.\n"
        "2) Include 3 bullet key points.\n"
        "3) End with one practice question."
    )



def _mock_answer(question: str) -> str:
    return (
        f"This is a mock tutor answer for: {question}\n"
        "Key points:\n"
        "- Concept explained from available textbook snippets.\n"
        "- Important terms are highlighted for revision.\n"
        "- Practice and recall are encouraged.\n"
        "Practice question: Write this concept in your own words with one real-life example."
    )



def _openai_chat(model: str, prompt: str, temperature: float) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return _mock_answer(prompt[:80])

    import requests

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    url = f"{base_url.rstrip('/')}/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()



def generate_answer(model: str, question: str, context: str, temperature: float = 0.2) -> tuple[str, UsageStats]:
    prompt = build_prompt(question=question, context=context)
    answer = _openai_chat(model=model, prompt=prompt, temperature=temperature)

    p_tokens = approx_tokens(prompt)
    c_tokens = approx_tokens(answer)
    total = p_tokens + c_tokens

    stats = UsageStats(
        prompt_chars=len(prompt),
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
        total_tokens=total,
        prompt_bytes=prompt_bytes(prompt),
        estimated_cost_usd=estimate_cost_usd(model=model, prompt_tokens=p_tokens, completion_tokens=c_tokens),
    )

    return answer, stats
