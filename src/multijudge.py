"""Multi-judge consensus system for CoverageGen.

Implements Phase 2 (component tagging) and Phase 3 (quality validation)
using a panel of N LLM judges with majority vote consensus.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .config import API_CONFIG, HYPERPARAMS, DomainConfig, Hyperparams
from .llm_client import LLMClient, parse_json_response

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class TagResult:
    """Result of multi-judge metadata tagging for a single query."""
    intent: str  # Consensus intent label
    persona: str  # Consensus persona label
    complexity: str  # Consensus complexity label
    intent_votes: dict[str, int] = field(default_factory=dict)
    persona_votes: dict[str, int] = field(default_factory=dict)
    complexity_votes: dict[str, int] = field(default_factory=dict)
    agreement_score: float = 0.0  # Fraction of unanimous tags
    per_judge: list[dict[str, Any]] = field(default_factory=list)
    raw_responses: list[str] = field(default_factory=list)


@dataclass
class QualityResult:
    """Result of multi-judge quality validation for a single query."""
    naturalness: float  # Mean across judges (1-5)
    relevance: float  # Mean across judges (1-5)
    specificity: float  # Mean across judges (1-5)
    passes: bool  # Whether all dimensions pass their thresholds
    per_judge: list[dict[str, Any]] = field(default_factory=list)
    raw_responses: list[str] = field(default_factory=list)

    @property
    def mean_quality(self) -> float:
        return (self.naturalness + self.relevance + self.specificity) / 3.0


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

TAGGING_PROMPT_TEMPLATE = """\
You are classifying evaluation queries for a {domain} agent.
Assign this query to exactly one category for each dimension.

Query: "{query}"

## Intent Categories
{intent_list}

## Persona Types
{persona_list}

## Complexity Levels
{complexity_list}

Classify the query along all three dimensions. Provide brief reasoning for each.

Respond in JSON:
{{"intent": "<intent_value>", "intent_reasoning": "...",
  "persona": "<persona_value>", "persona_reasoning": "...",
  "complexity": "<complexity_value>", "complexity_reasoning": "..."}}
"""

QUALITY_PROMPT_TEMPLATE = """\
Rate the following query for evaluating a {domain} agent on three
dimensions. Score each 1-5 and provide a brief rationale.

Query: "{query}"

1. Naturalness (1-5): Does this sound like something a real user would type?
   1 = clearly artificial, 5 = perfectly natural
2. Relevance (1-5): Would this query naturally arise when using a {domain} agent?
   1 = completely irrelevant, 5 = core use case
3. Specificity (1-5): Is this query specific enough to meaningfully test the agent?
   1 = hopelessly vague, 5 = clearly testable

Respond in JSON: {{"naturalness": X, "nat_rationale": "...",
"relevance": X, "rel_rationale": "...", "specificity": X, "spec_rationale": "..."}}
"""


# ---------------------------------------------------------------------------
# Multi-Judge System
# ---------------------------------------------------------------------------

class MultiJudge:
    """Multi-judge consensus system for tagging and quality validation.

    Uses N independent LLM judges (default: 3) and majority vote for
    categorical assignments. Uses mean scoring for quality dimensions.

    Args:
        models: List of model names for the judge panel.
        n_judges: Number of judges to use (uses first n from models list).
        provider: LLM provider ("auto", "openai", etc.).
        hyperparams: Pipeline hyperparameters.
    """

    def __init__(
        self,
        models: list[str] | None = None,
        n_judges: int | None = None,
        provider: str = "auto",
        hyperparams: Hyperparams | None = None,
    ):
        self.hp = hyperparams or HYPERPARAMS
        self.n_judges = n_judges or self.hp.n_judges

        if models is None:
            models = API_CONFIG.judge_models
        self.models = models[:self.n_judges]

        # Extend if fewer models than judges (cycle through available models)
        while len(self.models) < self.n_judges:
            self.models.append(self.models[len(self.models) % len(models)])

        self._clients: dict[str, LLMClient] = {}
        for model in self.models:
            if model not in self._clients:
                self._clients[model] = LLMClient()

    # ----- Phase 2: Metadata Tagging -----

    def tag_query(
        self,
        query: str,
        domain_config: DomainConfig,
    ) -> TagResult:
        """Assign structured metadata to a query via majority vote.

        Each judge independently classifies intent, persona, and complexity.
        The final label for each dimension is the majority vote across judges.

        Args:
            query: The evaluation query text.
            domain_config: Domain configuration with valid categories.

        Returns:
            TagResult with consensus labels and vote distributions.
        """
        # Build category descriptions for the prompt
        intent_list = "\n".join(
            f"- {e.value}: {domain_config.intent_descriptions.get(e, e.value)}"
            for e in domain_config.intents
        )
        persona_list = "\n".join(
            f"- {e.value}: {domain_config.persona_descriptions.get(e, e.value)}"
            for e in domain_config.personas
        )
        complexity_list = "\n".join(
            f"- {e.value}: {domain_config.complexity_descriptions.get(e, e.value)}"
            for e in domain_config.complexities
        )

        prompt = TAGGING_PROMPT_TEMPLATE.format(
            domain=domain_config.name,
            query=query,
            intent_list=intent_list,
            persona_list=persona_list,
            complexity_list=complexity_list,
        )

        # Collect judgments
        intent_votes: Counter = Counter()
        persona_votes: Counter = Counter()
        complexity_votes: Counter = Counter()
        per_judge = []
        raw_responses = []

        valid_intents = {e.value for e in domain_config.intents}
        valid_personas = {e.value for e in domain_config.personas}
        valid_complexities = {e.value for e in domain_config.complexities}

        for model in self.models:
            client = self._clients[model]
            client.phase = "phase2_tagging"

            try:
                response = client.generate(
                    prompt=prompt,
                    model=model,
                    temperature=self.hp.judging_temperature,
                    max_tokens=1024,
                )
                raw_responses.append(response)

                parsed = parse_json_response(response)
                if parsed is None:
                    logger.warning(f"Judge {model} returned unparseable response for tagging")
                    continue

                # Validate and count votes
                intent = parsed.get("intent", "")
                persona = parsed.get("persona", "")
                complexity = parsed.get("complexity", "")

                if intent in valid_intents:
                    intent_votes[intent] += 1
                else:
                    logger.debug(f"Judge {model} returned invalid intent: {intent}")

                if persona in valid_personas:
                    persona_votes[persona] += 1
                else:
                    logger.debug(f"Judge {model} returned invalid persona: {persona}")

                if complexity in valid_complexities:
                    complexity_votes[complexity] += 1
                else:
                    logger.debug(f"Judge {model} returned invalid complexity: {complexity}")

                per_judge.append({
                    "model": model,
                    "intent": intent,
                    "persona": persona,
                    "complexity": complexity,
                    "reasoning": {
                        "intent": parsed.get("intent_reasoning", ""),
                        "persona": parsed.get("persona_reasoning", ""),
                        "complexity": parsed.get("complexity_reasoning", ""),
                    },
                })

            except Exception as e:
                logger.warning(f"Judge {model} failed for tagging: {e}")
                raw_responses.append(f"ERROR: {e}")

        # Majority vote: most common label wins
        consensus_intent = intent_votes.most_common(1)[0][0] if intent_votes else domain_config.intents[0].value
        consensus_persona = persona_votes.most_common(1)[0][0] if persona_votes else domain_config.personas[0].value
        consensus_complexity = complexity_votes.most_common(1)[0][0] if complexity_votes else domain_config.complexities[0].value

        # Agreement score: fraction of dimensions with unanimous vote
        total_dims = 3
        unanimous = 0
        for votes in [intent_votes, persona_votes, complexity_votes]:
            if votes and votes.most_common(1)[0][1] == self.n_judges:
                unanimous += 1
        agreement = unanimous / total_dims

        return TagResult(
            intent=consensus_intent,
            persona=consensus_persona,
            complexity=consensus_complexity,
            intent_votes=dict(intent_votes),
            persona_votes=dict(persona_votes),
            complexity_votes=dict(complexity_votes),
            agreement_score=agreement,
            per_judge=per_judge,
            raw_responses=raw_responses,
        )

    # ----- Phase 3: Quality Validation -----

    def validate_quality(
        self,
        query: str,
        domain_config: DomainConfig,
    ) -> QualityResult:
        """Score a query on naturalness, relevance, and specificity (1-5).

        Each judge rates independently. Final scores are the mean across judges.
        A query passes iff all dimensions meet their thresholds.

        Args:
            query: The evaluation query text.
            domain_config: Domain configuration for context.

        Returns:
            QualityResult with mean scores and pass/fail.
        """
        prompt = QUALITY_PROMPT_TEMPLATE.format(
            domain=domain_config.name,
            query=query,
        )

        naturalness_scores = []
        relevance_scores = []
        specificity_scores = []
        per_judge = []
        raw_responses = []

        for model in self.models:
            client = self._clients[model]
            client.phase = "phase3_quality"

            try:
                response = client.generate(
                    prompt=prompt,
                    model=model,
                    temperature=self.hp.judging_temperature,
                    max_tokens=1024,
                )
                raw_responses.append(response)

                parsed = parse_json_response(response)
                if parsed is None:
                    logger.warning(f"Judge {model} returned unparseable response for quality")
                    continue

                nat = float(parsed.get("naturalness", 0))
                rel = float(parsed.get("relevance", 0))
                spec = float(parsed.get("specificity", 0))

                # Clamp to valid range
                nat = max(1.0, min(5.0, nat))
                rel = max(1.0, min(5.0, rel))
                spec = max(1.0, min(5.0, spec))

                naturalness_scores.append(nat)
                relevance_scores.append(rel)
                specificity_scores.append(spec)

                per_judge.append({
                    "model": model,
                    "naturalness": nat,
                    "relevance": rel,
                    "specificity": spec,
                    "rationale": {
                        "naturalness": parsed.get("nat_rationale", ""),
                        "relevance": parsed.get("rel_rationale", ""),
                        "specificity": parsed.get("spec_rationale", ""),
                    },
                })

            except Exception as e:
                logger.warning(f"Judge {model} failed for quality validation: {e}")
                raw_responses.append(f"ERROR: {e}")

        # Compute means
        mean_nat = sum(naturalness_scores) / len(naturalness_scores) if naturalness_scores else 0.0
        mean_rel = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0
        mean_spec = sum(specificity_scores) / len(specificity_scores) if specificity_scores else 0.0

        # Check thresholds
        passes = (
            mean_nat >= self.hp.quality_threshold_naturalness
            and mean_rel >= self.hp.quality_threshold_relevance
            and mean_spec >= self.hp.quality_threshold_specificity
        )

        return QualityResult(
            naturalness=round(mean_nat, 2),
            relevance=round(mean_rel, 2),
            specificity=round(mean_spec, 2),
            passes=passes,
            per_judge=per_judge,
            raw_responses=raw_responses,
        )

    # ----- Batch Operations -----

    def tag_queries_batch(
        self,
        queries: list[str],
        domain_config: DomainConfig,
        progress_callback=None,
    ) -> list[TagResult]:
        """Tag a batch of queries. Optional progress callback(i, total)."""
        results = []
        for i, query in enumerate(queries):
            result = self.tag_query(query, domain_config)
            results.append(result)
            if progress_callback:
                progress_callback(i + 1, len(queries))
        return results

    def validate_quality_batch(
        self,
        queries: list[str],
        domain_config: DomainConfig,
        progress_callback=None,
    ) -> list[QualityResult]:
        """Validate quality for a batch of queries. Optional progress callback(i, total)."""
        results = []
        for i, query in enumerate(queries):
            result = self.validate_quality(query, domain_config)
            results.append(result)
            if progress_callback:
                progress_callback(i + 1, len(queries))
        return results
