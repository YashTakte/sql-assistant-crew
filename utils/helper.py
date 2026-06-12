"""
Token usage and cost tracking.

Local models (Ollama) are free, so cost is always $0.00 - but we still surface
token counts because they show how much work each request did. For API
providers, cost is computed from per-1K-token pricing. Pricing lives in one
dict so adding a model is a one-line change.
"""

import re
from dataclasses import dataclass

# Price per 1,000 tokens, keyed by model name.
# Local Ollama models cost nothing to run.
# OpenAI prices are illustrative - verify against the current pricing page.
PRICING_PER_1K = {
    # OpenAI
    "gpt-4o-mini": {"input": 0.00015, "output": 0.00060},
    "gpt-4o":      {"input": 0.00250, "output": 0.01000},
    # Anything not listed (all Ollama tags) defaults to free below.
}


@dataclass
class Usage:
    """Token counts and resulting cost for one or more LLM calls."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "Usage") -> None:
        """Accumulate another Usage into this one (running total)."""
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cost_usd += other.cost_usd


def extract_token_counts(token_usage_str: str) -> tuple[int, int]:
    """
    Pull prompt/completion token counts out of CrewAI's token_usage object.

    CrewAI exposes a UsageMetrics object; stringifying it yields fields like
    'prompt_tokens=123 completion_tokens=45'. We parse defensively so a format
    change degrades to zeros rather than crashing.
    """
    prompt = completion = 0
    prompt_match = re.search(r"prompt_tokens=(\d+)", token_usage_str)
    completion_match = re.search(r"completion_tokens=(\d+)", token_usage_str)
    if prompt_match:
        prompt = int(prompt_match.group(1))
    if completion_match:
        completion = int(completion_match.group(1))
    return prompt, completion


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return USD cost for a call. Unlisted models (local) are free."""
    rates = PRICING_PER_1K.get(model)
    if rates is None:
        return 0.0  # Local / unknown model: no charge.
    return (prompt_tokens / 1000) * rates["input"] + \
           (completion_tokens / 1000) * rates["output"]


def usage_from_crew_output(crew_output, model: str) -> Usage:
    """Build a Usage object from a CrewAI kickoff result."""
    prompt_tokens, completion_tokens = extract_token_counts(
        str(crew_output.token_usage)
    )
    cost = calculate_cost(model, prompt_tokens, completion_tokens)
    return Usage(prompt_tokens, completion_tokens, cost)
