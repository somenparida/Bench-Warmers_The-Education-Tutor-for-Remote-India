from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelPrice:
    input_per_million: float
    output_per_million: float


MODEL_PRICES = {
    "gpt-4o-mini": ModelPrice(input_per_million=0.15, output_per_million=0.60),
    "gpt-4.1-mini": ModelPrice(input_per_million=0.40, output_per_million=1.60),
    "gpt-4.1-nano": ModelPrice(input_per_million=0.10, output_per_million=0.40),
}



def approx_tokens(text: str) -> int:
    # Lightweight approximation to avoid tokenizer dependency.
    return max(1, len(text) // 4)



def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = MODEL_PRICES.get(model, MODEL_PRICES["gpt-4o-mini"])
    in_cost = (prompt_tokens / 1_000_000) * pricing.input_per_million
    out_cost = (completion_tokens / 1_000_000) * pricing.output_per_million
    return in_cost + out_cost



def prompt_bytes(text: str) -> int:
    return len(text.encode("utf-8"))
