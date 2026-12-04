"""Unified LLM API client for CoverageGen.

Every model is reached through a single OpenAI-compatible chat-completions
endpoint, configured with LLM_API_KEY and LLM_API_BASE. Point LLM_API_BASE at
OpenAI, vLLM, LiteLLM, OpenRouter, or any vendor-neutral gateway that speaks
the OpenAI protocol. Model names are passed through verbatim as the `model`
field, so the same code path serves GPT, Claude, and open-weight judges.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from .config import API_CONFIG, MODEL_COSTS_PER_1K, AVAILABLE_MODELS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cost Tracker
# ---------------------------------------------------------------------------

@dataclass
class CostEntry:
    """A single API call cost record."""
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    phase: str
    timestamp: float = field(default_factory=time.time)


class CostTracker:
    """Tracks cumulative API costs across the pipeline."""

    def __init__(self):
        self.entries: list[CostEntry] = []

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        phase: str = "unknown",
    ) -> CostEntry:
        costs = MODEL_COSTS_PER_1K.get(model, {"input": 0.01, "output": 0.01})
        cost = (
            input_tokens / 1000 * costs["input"]
            + output_tokens / 1000 * costs["output"]
        )
        entry = CostEntry(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            phase=phase,
        )
        self.entries.append(entry)
        return entry

    @property
    def total_cost(self) -> float:
        return sum(e.cost_usd for e in self.entries)

    @property
    def total_calls(self) -> int:
        return len(self.entries)

    def cost_by_phase(self) -> dict[str, float]:
        by_phase: dict[str, float] = {}
        for e in self.entries:
            by_phase[e.phase] = by_phase.get(e.phase, 0) + e.cost_usd
        return by_phase

    def cost_by_model(self) -> dict[str, float]:
        by_model: dict[str, float] = {}
        for e in self.entries:
            by_model[e.model] = by_model.get(e.model, 0) + e.cost_usd
        return by_model

    def summary(self) -> str:
        lines = [
            f"Total API calls: {self.total_calls}",
            f"Total cost: ${self.total_cost:.4f}",
            "By phase:",
        ]
        for phase, cost in sorted(self.cost_by_phase().items()):
            lines.append(f"  {phase}: ${cost:.4f}")
        lines.append("By model:")
        for model, cost in sorted(self.cost_by_model().items()):
            lines.append(f"  {model}: ${cost:.4f}")
        return "\n".join(lines)


# Global cost tracker
COST_TRACKER = CostTracker()


# ---------------------------------------------------------------------------
# Transport: one OpenAI-compatible endpoint for every model
# ---------------------------------------------------------------------------

_cached_client = None


def _get_client():
    """Construct (once) an OpenAI-compatible client from the environment."""
    global _cached_client
    if _cached_client is None:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai>=1.40 is required. Install with `pip install -r requirements.txt`."
            ) from e

        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in, "
                "or export LLM_API_KEY before running."
            )
        _cached_client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("LLM_API_BASE", "https://api.openai.com/v1"),
        )
    return _cached_client


def _model_supports_temperature(model: str) -> bool:
    """Reasoning-class models reject temperature != 1."""
    return AVAILABLE_MODELS.get(model, {}).get("supports_temperature", True)


def _call_chat_completions(
    prompt: str,
    model: str,
    temperature: float | None = None,
    max_tokens: int = 4096,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Call the configured endpoint. Returns content plus token usage."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }
    if temperature is not None and _model_supports_temperature(model):
        kwargs["temperature"] = temperature

    resp = _get_client().chat.completions.create(**kwargs)
    usage = resp.usage
    return {
        "content": (resp.choices[0].message.content or "").strip(),
        "input_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
        "model": model,
    }


def _route_model(model: str) -> tuple:
    """Single route: every model goes through the OpenAI-compatible endpoint."""
    return _call_chat_completions, model

# ---------------------------------------------------------------------------
# Unified LLM Client
# ---------------------------------------------------------------------------

class LLMClient:
    """Unified LLM client. Every model goes through one OpenAI-compatible endpoint.

    All models (GPT-5.4, GPT-5 Chat, Claude Sonnet 4.6, Claude Haiku 4.5, DeepSeek-V3.2) are accessed
    Configure LLM_API_KEY and LLM_API_BASE once; every model name below is then
    routed through the same chat-completions call.

    Usage:
        client = LLMClient(phase="phase2_tagging")
        response = client.generate("What is 2+2?", model="GPT-5.4 Reasoning")
        responses = client.generate_batch(prompts, model="Claude Sonnet 4.6")

    Available models:
        - GPT-5.4 Reasoning: GPT-5.4 reasoning (strongest, no temperature)
        - GPT-5 Chat:   GPT-5 chat (supports temperature)
        - Claude Sonnet 4.6: Claude Sonnet 4.6
    """

    def __init__(self, phase: str = "unknown"):
        """Initialize the LLM client.

        Args:
            phase: Pipeline phase name for cost tracking.
        """
        self.phase = phase
        self.cost_tracker = COST_TRACKER

    def generate(
        self,
        prompt: str,
        model: str = "GPT-5.4 Reasoning",
        temperature: float | None = 0.0,
        max_tokens: int = 4096,
        system_prompt: str | None = None,
        retries: int | None = None,
        retry_delay: float | None = None,
    ) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: The user prompt.
            model: Model name passed to the endpoint (e.g., "GPT-5.4 Reasoning").
            temperature: Sampling temperature (None for model default).
            max_tokens: Maximum output tokens.
            system_prompt: Optional system prompt.
            retries: Override default retry count.
            retry_delay: Override default retry delay.

        Returns:
            Generated text content.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        max_retries = retries if retries is not None else API_CONFIG.retry_max
        delay = retry_delay if retry_delay is not None else API_CONFIG.retry_delay

        provider_fn, provider_model = self._resolve_provider(model)

        for attempt in range(1 + max_retries):
            try:
                result = provider_fn(
                    prompt=prompt,
                    model=provider_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                )

                # Track cost
                self.cost_tracker.record(
                    model=model,
                    input_tokens=result["input_tokens"],
                    output_tokens=result["output_tokens"],
                    phase=self.phase,
                )

                return result["content"]

            except Exception as e:
                if attempt < max_retries:
                    logger.warning(
                        f"API call failed (model={model}, attempt={attempt+1}/{max_retries+1}): {e}. "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                    delay *= 1.5  # Exponential backoff
                else:
                    raise RuntimeError(
                        f"API call failed after {max_retries + 1} attempts (model={model}): {e}"
                    ) from e

        # Should not reach here, but satisfy type checker
        raise RuntimeError("Unexpected code path in generate()")

    def generate_batch(
        self,
        prompts: list[str],
        model: str = "GPT-5.4 Reasoning",
        temperature: float | None = 0.0,
        max_tokens: int = 4096,
        system_prompt: str | None = None,
        batch_size: int | None = None,
        delay_between_calls: float = 0.1,
    ) -> list[str | None]:
        """Generate responses for a batch of prompts.

        Processes sequentially with rate limiting. Returns None for failed calls.

        Args:
            prompts: List of prompts.
            model: Model to use.
            temperature: Sampling temperature.
            max_tokens: Max output tokens.
            system_prompt: Optional system prompt.
            batch_size: Not used for batching (sequential), included for API compat.
            delay_between_calls: Seconds to sleep between calls for rate limiting.

        Returns:
            List of responses (None for failures).
        """
        results: list[str | None] = []
        for i, prompt in enumerate(prompts):
            try:
                response = self.generate(
                    prompt=prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                )
                results.append(response)
            except RuntimeError as e:
                logger.error(f"Batch item {i} failed: {e}")
                results.append(None)

            if delay_between_calls > 0 and i < len(prompts) - 1:
                time.sleep(delay_between_calls)

        return results

    def _resolve_provider(self, model: str) -> tuple:
        """Route the model to the configured endpoint."""
        return _route_model(model)


# ---------------------------------------------------------------------------
# JSON response parsing (shared utility)
# ---------------------------------------------------------------------------

def parse_json_response(response: str | None) -> dict | None:
    """Extract a JSON object from LLM response (handles markdown fences)."""
    if response is None:
        return None
    json_match = re.search(r"\{.*\}", response, re.DOTALL)
    if not json_match:
        return None
    try:
        return json.loads(json_match.group())
    except json.JSONDecodeError:
        return None


def parse_json_array_response(response: str | None) -> list[dict] | None:
    """Extract a JSON array from LLM response (handles markdown fences)."""
    if response is None:
        return None
    array_match = re.search(r"\[.*\]", response, re.DOTALL)
    if not array_match:
        return None
    try:
        result = json.loads(array_match.group())
        if isinstance(result, list):
            return result
        return None
    except json.JSONDecodeError:
        return None
