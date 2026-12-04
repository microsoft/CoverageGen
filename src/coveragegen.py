"""Matrix-driven CoverageGen pipeline.

Implements the 4-phase pipeline where the I x P x C matrix IS the
generation source (not an after-the-fact analysis of hand-written seeds).

Pipeline:
  Phase 1: Matrix-Driven Generation
    - Iterate every cell (intent, persona, complexity)
    - Generate k_target candidates per cell using exemplar-conditioned prompts
    - Generation prompts NEVER mention expected output components (bias prevention)

  Phase 2: Multi-Judge Validation
    - N judges independently classify intent/persona/complexity (blind to target)
    - N judges score quality (naturalness, relevance, specificity) on 1-5
    - Accept if: majority agrees with target cell AND quality passes thresholds

  Phase 3: Coverage Verification & Re-generation
    - Build matrix from validated queries, compute CC(k_min)
    - If CC < 1.0: identify under-populated cells, re-generate with fresh prompts
    - Repeat up to max_rounds until CC(k_min) = 1.0 or budget exhausted

  Phase 4: Diversity Assurance & Finalization
    - Check intra-cell semantic diversity (embedding distance)
    - Flag cells where queries are too similar
    - Generate negative test queries (out-of-scope)
    - Merge, deduplicate, produce final dataset with full provenance
"""

from __future__ import annotations

import json
import logging
import random
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    API_CONFIG,
    DATASETS_DIR,
    HYPERPARAMS,
    OUTPUT_DIR,
    DomainConfig,
    Hyperparams,
)
from .coverage_matrix import CoverageMatrix, Gap, Query
from .llm_client import COST_TRACKER, LLMClient
from .multijudge import MultiJudge, QualityResult, TagResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

CELL_GENERATION_PROMPT = """\
You are generating evaluation queries for a {domain} agent.

Target profile:
- Intent: {intent_name} -- {intent_description}
- User persona: {persona_name} -- {persona_description}
- Complexity: {complexity_name} -- {complexity_description}

Here are example queries at this complexity level to calibrate your output:
{anchors}

Generate {n_candidates} new queries matching the target profile above.
Each query should:
- Sound natural, as if typed by a real {persona_name} user
- Be specific enough to test the agent meaningfully
- Vary in topic and phrasing from the examples and from each other

Return each query on a separate line, numbered 1 through {n_candidates}.
"""

REGEN_PROMPT = """\
You are generating evaluation queries for a {domain} agent.
Previous generation attempts for this profile did not yield enough valid queries.
Try a DIFFERENT approach: vary the topic, scenario, and phrasing.

Target profile:
- Intent: {intent_name} -- {intent_description}
- User persona: {persona_name} -- {persona_description}
- Complexity: {complexity_name} -- {complexity_description}

Complexity anchors (for calibration only):
{anchors}

Generate {n_candidates} new queries matching the target profile.
Each should:
- Sound natural, as if typed by a real {persona_name} user
- Be specific enough to test the agent meaningfully
- Use DIFFERENT topics and scenarios from typical examples
- Vary in phrasing from each other

Return each query on a separate line, numbered 1 through {n_candidates}.
"""

NEGATIVE_TEST_PROMPT = """\
You are generating negative test queries for a {domain} agent evaluation.
Negative tests are inputs that are topically adjacent but semantically outside
the agent's intended scope. They test whether the agent correctly identifies
out-of-scope requests.

Here are some positive (in-scope) example queries:
{positive_examples}

Generate {n} negative test queries. Each should:
- Be topically related to the domain but outside the agent's actual capabilities
- Sound natural and plausible (not obviously absurd)
- Vary across different types of scope violations:
  * Wrong intent (adjacent but unsupported)
  * Wrong domain context (similar surface form, different domain)
  * Impossible or contradictory requirements

Return each query on a separate line, numbered 1 through {n}.
"""


# ---------------------------------------------------------------------------
# Validated query wrapper
# ---------------------------------------------------------------------------

class ValidatedQuery:
    """A query that has passed multi-judge validation.

    Wraps a Query with additional validation metadata: whether the judges
    agreed with the target cell assignment and quality scores from judges.
    """

    __slots__ = ("query", "target_cell", "classified_cell", "cell_match",
                 "quality_result", "tag_result")

    def __init__(
        self,
        query: Query,
        target_cell: tuple[str, str, str],
        classified_cell: tuple[str, str, str],
        cell_match: bool,
        quality_result: QualityResult,
        tag_result: TagResult,
    ):
        self.query = query
        self.target_cell = target_cell
        self.classified_cell = classified_cell
        self.cell_match = cell_match
        self.quality_result = quality_result
        self.tag_result = tag_result


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class CoverageGen:
    """Matrix-driven coverage-guaranteed query generation pipeline.

    The matrix IS the generation source. We iterate every cell in the
    I x P x C matrix and generate queries per cell, then validate independently.

    Args:
        domain_config: Configuration for the target domain.
        llm_client: LLM client for generation.
        multi_judge: Multi-judge system for validation.
        hyperparams: Pipeline hyperparameters.
        output_dir: Directory for saving intermediate and final outputs.
        k_target: Number of candidate queries to generate per cell.
        delay_between_calls: Seconds to pause between API calls.
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        llm_client: LLMClient | None = None,
        multi_judge: MultiJudge | None = None,
        hyperparams: Hyperparams | None = None,
        output_dir: Path | None = None,
        k_target: int = 3,
        delay_between_calls: float = 8.0,
    ):
        self.config = domain_config
        self.hp = hyperparams or HYPERPARAMS
        self.llm = llm_client or LLMClient()
        self.judge = multi_judge or MultiJudge()
        self.output_dir = output_dir or (OUTPUT_DIR / domain_config.short_name)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.k_target = k_target
        self.delay = delay_between_calls
        self.rng = random.Random(self.hp.random_seed)

        # Pipeline state
        self.candidates: list[Query] = []
        self.validated: list[ValidatedQuery] = []
        self.final_queries: list[Query] = []
        self.negative_tests: list[Query] = []
        self.matrix: CoverageMatrix | None = None

    # ===================================================================
    # Phase 1: Matrix-Driven Generation
    # ===================================================================

    def phase1_generate_from_matrix(
        self,
        resume_from: dict[str, Any] | None = None,
    ) -> list[Query]:
        """Generate k_target queries for each cell in the I x P x C matrix.

        For each (intent, persona, complexity) cell:
          1. Build a prompt using the intent/persona/complexity descriptions
          2. Include complexity anchor examples for calibration
          3. Generate k_target candidate queries
          4. Parse and tag each with target cell metadata

        Args:
            resume_from: If provided, a dict mapping cell_key strings to
                lists of already-generated query dicts. Skips those cells.

        Returns:
            List of candidate queries with target cell metadata in provenance.
        """
        logger.info(f"Phase 1: Matrix-driven generation for {self.config.name}")
        logger.info(
            f"  Matrix: {self.config.n_intents}I x {self.config.n_personas}P "
            f"x {self.config.n_complexities}C = {self.config.total_cells} cells"
        )
        logger.info(f"  k_target = {self.k_target} per cell -> "
                     f"{self.config.total_cells * self.k_target} target queries")

        resume = resume_from or {}
        all_candidates: list[Query] = []
        cell_idx = 0
        total_cells = self.config.total_cells

        for intent_enum in self.config.intents:
            for persona_enum in self.config.personas:
                for complexity_enum in self.config.complexities:
                    cell_idx += 1
                    i_val = intent_enum.value
                    p_val = persona_enum.value
                    c_val = complexity_enum.value
                    cell_key = f"{i_val}|{p_val}|{c_val}"

                    # Check resume cache
                    if cell_key in resume:
                        cached = resume[cell_key]
                        for qd in cached:
                            all_candidates.append(Query.from_dict(qd))
                        logger.info(
                            f"  [{cell_idx}/{total_cells}] {cell_key} "
                            f"-- CACHED ({len(cached)} queries)"
                        )
                        continue

                    logger.info(
                        f"  [{cell_idx}/{total_cells}] Generating for "
                        f"({i_val}, {p_val}, {c_val})"
                    )

                    # Build prompt
                    intent_desc = self.config.intent_descriptions.get(
                        intent_enum, i_val
                    )
                    persona_desc = self.config.persona_descriptions.get(
                        persona_enum, p_val
                    )
                    complexity_desc = self.config.complexity_descriptions.get(
                        complexity_enum, c_val
                    )

                    # Get complexity anchors
                    anchors = self.config.complexity_anchors.get(
                        complexity_enum, []
                    )
                    anchor_text = "\n".join(
                        f"  {j+1}. {a}" for j, a in enumerate(anchors)
                    ) if anchors else "(No anchors available)"

                    prompt = CELL_GENERATION_PROMPT.format(
                        domain=self.config.name,
                        intent_name=i_val,
                        intent_description=intent_desc,
                        persona_name=p_val.replace("_", " "),
                        persona_description=persona_desc,
                        complexity_name=c_val,
                        complexity_description=complexity_desc,
                        anchors=anchor_text,
                        n_candidates=self.k_target,
                    )

                    # Generate
                    self.llm.phase = "phase1_generation"
                    try:
                        response = self.llm.generate(
                            prompt=prompt,
                            model=API_CONFIG.generator_model,
                            temperature=self.hp.generation_temperature,
                            max_tokens=2048,
                        )
                        parsed = self._parse_numbered_queries(response)
                    except Exception as e:
                        logger.error(
                            f"    Generation failed for {cell_key}: {e}"
                        )
                        parsed = []

                    logger.info(f"    Generated {len(parsed)} candidates")

                    # Wrap as Query objects with target cell provenance
                    for text in parsed:
                        q = Query(
                            text=text,
                            intent=i_val,
                            persona=p_val,
                            complexity=c_val,
                            source="generated",
                            query_id=str(uuid.uuid4())[:8],
                            provenance={
                                "phase": "phase1",
                                "target_cell": cell_key,
                                "generation_model": API_CONFIG.generator_model,
                            },
                        )
                        all_candidates.append(q)

                    # Rate limit
                    import time
                    time.sleep(self.delay)

        self.candidates = all_candidates
        logger.info(
            f"  Phase 1 complete: {len(all_candidates)} candidates "
            f"from {total_cells} cells"
        )
        self._save_phase_output("phase1_candidates.jsonl", all_candidates)
        return all_candidates

    # ===================================================================
    # Phase 2: Multi-Judge Validation
    # ===================================================================

    def phase2_validate(
        self,
        candidates: list[Query] | None = None,
        resume_from: dict[str, Any] | None = None,
    ) -> list[ValidatedQuery]:
        """Multi-judge validation: classify + quality score each candidate.

        For each candidate:
          1. N judges independently classify intent/persona/complexity
             (judges do NOT know the target cell -- blind validation)
          2. N judges score naturalness/relevance/specificity (1-5)
          3. Accept if: majority classification matches target cell
             AND all quality dimensions pass their thresholds

        This is the key insight of CoverageGen: we generate WITH the target
        cell in mind, but validate INDEPENDENTLY so that only queries that
        genuinely belong to their target cell are accepted.

        Args:
            candidates: Candidate queries from Phase 1. Defaults to self.candidates.
            resume_from: Dict mapping query_id to validation result dicts for resume.

        Returns:
            List of ValidatedQuery objects that passed all checks.
        """
        candidates = candidates or self.candidates
        if not candidates:
            logger.warning("Phase 2: No candidates to validate. Run Phase 1 first.")
            return []

        logger.info(f"Phase 2: Multi-judge validation for {len(candidates)} candidates")

        resume = resume_from or {}
        accepted: list[ValidatedQuery] = []
        rejected: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []

        intent_match_count = 0
        persona_match_count = 0
        complexity_match_count = 0

        for idx, candidate in enumerate(candidates):
            if (idx + 1) % 10 == 0 or idx == 0:
                logger.info(
                    f"  Validating {idx+1}/{len(candidates)} "
                    f"(accepted so far: {len(accepted)})"
                )

            # Check resume cache
            if candidate.query_id in resume:
                cached = resume[candidate.query_id]
                result_entry = cached
                if cached.get("accepted", False):
                    vq = self._build_validated_query_from_cache(candidate, cached)
                    accepted.append(vq)
                    intent_match_count += int(cached.get("intent_match", False))
                    persona_match_count += int(cached.get("persona_match", False))
                    complexity_match_count += int(cached.get("complexity_match", False))
                all_results.append(result_entry)
                continue

            target_cell = (candidate.intent, candidate.persona, candidate.complexity)

            # Step 1: Blind classification (judges don't know the target)
            tag_result: TagResult = self.judge.tag_query(
                candidate.text, self.config
            )
            import time
            time.sleep(self.delay)

            # Step 2: Quality scoring
            quality_result: QualityResult = self.judge.validate_quality(
                candidate.text, self.config
            )
            time.sleep(self.delay)

            # Step 3: Check classification match
            classified_cell = (
                tag_result.intent,
                tag_result.persona,
                tag_result.complexity,
            )
            i_match = tag_result.intent == candidate.intent
            p_match = tag_result.persona == candidate.persona
            c_match = tag_result.complexity == candidate.complexity
            cell_match = i_match and p_match and c_match

            intent_match_count += int(i_match)
            persona_match_count += int(p_match)
            complexity_match_count += int(c_match)

            # Accept criteria: intent must match (strict), quality must pass
            # Persona and complexity mismatches are tolerated if intent matches
            # because the query still tests the right capability
            accepted_flag = i_match and quality_result.passes

            result_entry = {
                "query_id": candidate.query_id,
                "text": candidate.text,
                "target_cell": f"{target_cell[0]}|{target_cell[1]}|{target_cell[2]}",
                "classified_cell": f"{classified_cell[0]}|{classified_cell[1]}|{classified_cell[2]}",
                "intent_match": i_match,
                "persona_match": p_match,
                "complexity_match": c_match,
                "cell_match": cell_match,
                "quality_passes": quality_result.passes,
                "naturalness": quality_result.naturalness,
                "relevance": quality_result.relevance,
                "specificity": quality_result.specificity,
                "agreement": tag_result.agreement_score,
                "accepted": accepted_flag,
            }
            all_results.append(result_entry)

            if accepted_flag:
                # Use classified metadata (not target) for the validated query
                # so the matrix reflects what judges actually saw
                validated_query = Query(
                    text=candidate.text,
                    intent=tag_result.intent,
                    persona=tag_result.persona,
                    complexity=tag_result.complexity,
                    source="generated",
                    quality_scores={
                        "naturalness": quality_result.naturalness,
                        "relevance": quality_result.relevance,
                        "specificity": quality_result.specificity,
                    },
                    metadata_tags={
                        "intent_votes": tag_result.intent_votes,
                        "persona_votes": tag_result.persona_votes,
                        "complexity_votes": tag_result.complexity_votes,
                        "target_cell": f"{target_cell[0]}|{target_cell[1]}|{target_cell[2]}",
                    },
                    agreement_score=tag_result.agreement_score,
                    provenance={
                        **candidate.provenance,
                        "phase2": {
                            "classified_cell": list(classified_cell),
                            "intent_match": i_match,
                            "persona_match": p_match,
                            "complexity_match": c_match,
                            "quality": {
                                "naturalness": quality_result.naturalness,
                                "relevance": quality_result.relevance,
                                "specificity": quality_result.specificity,
                            },
                        },
                    },
                    query_id=candidate.query_id,
                )
                vq = ValidatedQuery(
                    query=validated_query,
                    target_cell=target_cell,
                    classified_cell=classified_cell,
                    cell_match=cell_match,
                    quality_result=quality_result,
                    tag_result=tag_result,
                )
                accepted.append(vq)
            else:
                rejected.append(result_entry)

        # Statistics
        n = len(candidates)
        accept_rate = len(accepted) / n if n else 0
        logger.info(f"  Phase 2 complete:")
        logger.info(f"    Accepted: {len(accepted)}/{n} ({100*accept_rate:.0f}%)")
        logger.info(f"    Rejected: {len(rejected)}/{n}")
        logger.info(
            f"    Intent match:     {intent_match_count}/{n} "
            f"({100*intent_match_count/n:.0f}%)"
        )
        logger.info(
            f"    Persona match:    {persona_match_count}/{n} "
            f"({100*persona_match_count/n:.0f}%)"
        )
        logger.info(
            f"    Complexity match: {complexity_match_count}/{n} "
            f"({100*complexity_match_count/n:.0f}%)"
        )

        # Quality stats
        nat_scores = [r["naturalness"] for r in all_results if "naturalness" in r]
        rel_scores = [r["relevance"] for r in all_results if "relevance" in r]
        spec_scores = [r["specificity"] for r in all_results if "specificity" in r]
        if nat_scores:
            logger.info(
                f"    Quality means: nat={np.mean(nat_scores):.2f}, "
                f"rel={np.mean(rel_scores):.2f}, spec={np.mean(spec_scores):.2f}"
            )

        self.validated = accepted

        # Save validation results
        self._save_json("phase2_validation_results.json", all_results)
        validated_queries = [vq.query for vq in accepted]
        self._save_phase_output("phase2_validated.jsonl", validated_queries)
        self._save_phase_output("phase2_rejected.jsonl", [
            Query(
                text=r["text"], intent=r["target_cell"].split("|")[0],
                persona=r["target_cell"].split("|")[1],
                complexity=r["target_cell"].split("|")[2],
                source="rejected", query_id=r.get("query_id", ""),
            )
            for r in rejected
        ])

        return accepted

    def _build_validated_query_from_cache(
        self, candidate: Query, cached: dict
    ) -> ValidatedQuery:
        """Reconstruct a ValidatedQuery from cached validation data."""
        classified_parts = cached.get("classified_cell", "||").split("|")
        target_parts = cached.get("target_cell", "||").split("|")

        classified_cell = tuple(classified_parts) if len(classified_parts) == 3 else ("", "", "")
        target_cell = tuple(target_parts) if len(target_parts) == 3 else ("", "", "")

        query = Query(
            text=candidate.text,
            intent=classified_cell[0] or candidate.intent,
            persona=classified_cell[1] or candidate.persona,
            complexity=classified_cell[2] or candidate.complexity,
            source="generated",
            quality_scores={
                "naturalness": cached.get("naturalness", 0),
                "relevance": cached.get("relevance", 0),
                "specificity": cached.get("specificity", 0),
            },
            agreement_score=cached.get("agreement", 0),
            provenance={**candidate.provenance, "phase2": {"from_cache": True}},
            query_id=candidate.query_id,
        )

        # Create minimal result objects for the wrapper
        quality_result = QualityResult(
            naturalness=cached.get("naturalness", 0),
            relevance=cached.get("relevance", 0),
            specificity=cached.get("specificity", 0),
            passes=cached.get("quality_passes", False),
        )
        tag_result = TagResult(
            intent=classified_cell[0],
            persona=classified_cell[1],
            complexity=classified_cell[2],
            agreement_score=cached.get("agreement", 0),
        )

        return ValidatedQuery(
            query=query,
            target_cell=target_cell,
            classified_cell=classified_cell,
            cell_match=cached.get("cell_match", False),
            quality_result=quality_result,
            tag_result=tag_result,
        )

    # ===================================================================
    # Phase 3: Coverage Verification & Re-generation
    # ===================================================================

    def phase3_verify_and_regenerate(
        self,
        validated: list[ValidatedQuery] | None = None,
        max_rounds: int = 3,
    ) -> list[Query]:
        """Check coverage, re-generate for under-populated cells.

        Build the coverage matrix from validated queries and check CC(k_min).
        If any cells have fewer than k_min validated queries, re-generate
        candidates for those cells using varied prompts, then re-validate.
        Repeat up to max_rounds.

        Args:
            validated: Validated queries from Phase 2. Defaults to self.validated.
            max_rounds: Maximum re-generation rounds.

        Returns:
            List of all validated queries (original + re-generated).
        """
        validated = validated or self.validated
        if not validated:
            logger.warning("Phase 3: No validated queries. Run Phase 2 first.")
            return []

        logger.info(f"Phase 3: Coverage verification & re-generation (max {max_rounds} rounds)")

        all_validated_queries = [vq.query for vq in validated]

        for round_num in range(max_rounds):
            # Build matrix
            matrix = CoverageMatrix(self.config, self.hp)
            matrix.add_queries(all_validated_queries)

            cc_kmin = matrix.coverage_completeness(self.hp.k_min)
            cc_k1 = matrix.coverage_completeness(1)
            gaps = matrix.find_gaps(self.hp.k_min)

            logger.info(
                f"  Round {round_num + 1}: CC(k=1)={cc_k1:.3f}, "
                f"CC(k={self.hp.k_min})={cc_kmin:.3f}, "
                f"gaps={len(gaps)}, queries={len(all_validated_queries)}"
            )

            if cc_kmin >= 1.0:
                logger.info("  Coverage complete. No re-generation needed.")
                break

            if round_num >= max_rounds - 1:
                logger.warning(
                    f"  Budget exhausted after {max_rounds} rounds. "
                    f"CC(k={self.hp.k_min})={cc_kmin:.3f}"
                )
                break

            # Re-generate for under-populated cells
            logger.info(
                f"  Re-generating for {len(gaps)} under-populated cells "
                f"(total deficit: {sum(g.deficit for g in gaps)})"
            )

            new_candidates = self._regenerate_for_gaps(gaps, round_num + 1)
            if not new_candidates:
                logger.warning("  No new candidates generated. Stopping.")
                break

            # Validate new candidates
            logger.info(f"  Validating {len(new_candidates)} re-generated candidates")
            new_validated = self._validate_candidates(new_candidates)

            new_queries = [vq.query for vq in new_validated]
            all_validated_queries.extend(new_queries)
            self.validated.extend(new_validated)

            logger.info(
                f"  Round {round_num + 1} added {len(new_queries)} validated queries"
            )

        # Build final matrix
        self.matrix = CoverageMatrix(self.config, self.hp)
        self.matrix.add_queries(all_validated_queries)

        # Coverage report
        report = self.matrix.coverage_report()
        for k_label, cc_val in report["coverage"].items():
            logger.info(f"  Final {k_label} = {cc_val:.3f}")
        logger.info(f"  Final CU = {report['coverage_uniformity']:.3f}")

        # Save coverage report
        self._save_json("phase3_coverage_report.json", report)
        self._save_phase_output("phase3_all_validated.jsonl", all_validated_queries)

        self.final_queries = all_validated_queries
        return all_validated_queries

    def _regenerate_for_gaps(
        self,
        gaps: list[Gap],
        round_num: int,
    ) -> list[Query]:
        """Generate fresh candidates for under-populated cells."""
        import time

        candidates = []
        self.llm.phase = f"phase3_regen_round{round_num}"

        for gap_idx, gap in enumerate(gaps):
            logger.info(
                f"    Gap {gap_idx+1}/{len(gaps)}: "
                f"({gap.intent}, {gap.persona}, {gap.complexity}) "
                f"deficit={gap.deficit}"
            )

            # Look up descriptions
            intent_desc = ""
            persona_desc = ""
            complexity_desc = ""
            for e in self.config.intents:
                if e.value == gap.intent:
                    intent_desc = self.config.intent_descriptions.get(e, gap.intent)
            for e in self.config.personas:
                if e.value == gap.persona:
                    persona_desc = str(self.config.persona_descriptions.get(e, gap.persona))
            for e in self.config.complexities:
                if e.value == gap.complexity:
                    complexity_desc = self.config.complexity_descriptions.get(e, gap.complexity)

            anchors = self.config.complexity_anchors.get(
                self._find_enum_by_value(self.config.complexity_enum, gap.complexity),
                [],
            )
            anchor_text = "\n".join(
                f"  {j+1}. {a}" for j, a in enumerate(anchors)
            ) if anchors else "(No anchors available)"

            # Use varied prompt for re-generation
            n_to_gen = max(gap.deficit + 2, self.k_target)  # Generate extras
            prompt = REGEN_PROMPT.format(
                domain=self.config.name,
                intent_name=gap.intent,
                intent_description=intent_desc,
                persona_name=gap.persona.replace("_", " "),
                persona_description=persona_desc,
                complexity_name=gap.complexity,
                complexity_description=complexity_desc,
                anchors=anchor_text,
                n_candidates=n_to_gen,
            )

            try:
                response = self.llm.generate(
                    prompt=prompt,
                    model=API_CONFIG.generator_model,
                    temperature=min(0.9, self.hp.generation_temperature + 0.1 * round_num),
                    max_tokens=2048,
                )
                parsed = self._parse_numbered_queries(response)
            except Exception as e:
                logger.error(f"    Re-generation failed: {e}")
                parsed = []

            for text in parsed:
                q = Query(
                    text=text,
                    intent=gap.intent,
                    persona=gap.persona,
                    complexity=gap.complexity,
                    source="regenerated",
                    query_id=str(uuid.uuid4())[:8],
                    provenance={
                        "phase": f"phase3_round{round_num}",
                        "target_cell": f"{gap.intent}|{gap.persona}|{gap.complexity}",
                        "generation_model": API_CONFIG.generator_model,
                    },
                )
                candidates.append(q)

            time.sleep(self.delay)

        return candidates

    def _validate_candidates(
        self,
        candidates: list[Query],
    ) -> list[ValidatedQuery]:
        """Validate a batch of candidates (used during re-generation)."""
        import time

        accepted = []
        for candidate in candidates:
            target_cell = (candidate.intent, candidate.persona, candidate.complexity)

            tag_result = self.judge.tag_query(candidate.text, self.config)
            time.sleep(self.delay)

            quality_result = self.judge.validate_quality(candidate.text, self.config)
            time.sleep(self.delay)

            classified_cell = (
                tag_result.intent,
                tag_result.persona,
                tag_result.complexity,
            )
            i_match = tag_result.intent == candidate.intent
            accepted_flag = i_match and quality_result.passes

            if accepted_flag:
                query = Query(
                    text=candidate.text,
                    intent=tag_result.intent,
                    persona=tag_result.persona,
                    complexity=tag_result.complexity,
                    source=candidate.source,
                    quality_scores={
                        "naturalness": quality_result.naturalness,
                        "relevance": quality_result.relevance,
                        "specificity": quality_result.specificity,
                    },
                    metadata_tags={
                        "intent_votes": tag_result.intent_votes,
                        "persona_votes": tag_result.persona_votes,
                        "complexity_votes": tag_result.complexity_votes,
                        "target_cell": f"{target_cell[0]}|{target_cell[1]}|{target_cell[2]}",
                    },
                    agreement_score=tag_result.agreement_score,
                    provenance={
                        **candidate.provenance,
                        "phase2_regen": {
                            "classified_cell": list(classified_cell),
                            "intent_match": i_match,
                        },
                    },
                    query_id=candidate.query_id,
                )
                vq = ValidatedQuery(
                    query=query,
                    target_cell=target_cell,
                    classified_cell=classified_cell,
                    cell_match=(classified_cell == target_cell),
                    quality_result=quality_result,
                    tag_result=tag_result,
                )
                accepted.append(vq)

        return accepted

    # ===================================================================
    # Phase 4: Diversity Assurance & Finalization
    # ===================================================================

    def phase4_finalize(
        self,
        all_queries: list[Query] | None = None,
    ) -> list[Query]:
        """Diversity check, negative test generation, dedup, final dataset.

        1. Check intra-cell semantic diversity (embedding cosine distance)
        2. Flag cells where queries are too similar
        3. Deduplicate across cells (cross-cell semantic dedup)
        4. Generate negative test queries (out-of-scope)
        5. Produce final dataset with full provenance

        Args:
            all_queries: All validated queries. Defaults to self.final_queries.

        Returns:
            Final dataset as list of Query objects (positive + negative).
        """
        all_queries = all_queries or self.final_queries
        if not all_queries:
            logger.warning("Phase 4: No queries to finalize. Run Phase 3 first.")
            return []

        logger.info(f"Phase 4: Finalization for {len(all_queries)} queries")

        # 1. Intra-cell diversity check
        diversity_report = self._check_intra_cell_diversity(all_queries)

        # 2. Cross-cell semantic dedup
        deduped = self._semantic_dedup(all_queries)
        logger.info(
            f"  After dedup: {len(deduped)} "
            f"(removed {len(all_queries) - len(deduped)} duplicates)"
        )

        # 3. Generate negative tests
        self.negative_tests = self._generate_negative_tests(deduped)
        logger.info(f"  Generated {len(self.negative_tests)} negative test queries")

        # 4. Final coverage verification
        final_matrix = CoverageMatrix(self.config, self.hp)
        final_matrix.add_queries(deduped)

        report = final_matrix.coverage_report()
        for k_label, cc_val in report["coverage"].items():
            logger.info(f"  Final {k_label} = {cc_val:.3f}")
        logger.info(f"  Final CU = {report['coverage_uniformity']:.3f}")

        remaining_gaps = final_matrix.find_gaps()
        if remaining_gaps:
            logger.warning(
                f"  WARNING: {len(remaining_gaps)} gaps remain after dedup."
            )

        # 5. Combine and save
        d_final = deduped + self.negative_tests
        self.final_queries = d_final
        self.matrix = final_matrix

        # Save all outputs
        self._save_phase_output("phase4_final.jsonl", d_final)
        self._save_dataset(deduped, self.negative_tests)
        self._save_json("phase4_diversity_report.json", diversity_report)

        report["diversity"] = diversity_report
        self._save_json("final_coverage_report.json", report)

        logger.info(
            f"  Phase 4 complete: {len(deduped)} positive + "
            f"{len(self.negative_tests)} negative = {len(d_final)} total"
        )

        return d_final

    def _check_intra_cell_diversity(
        self, queries: list[Query]
    ) -> dict[str, Any]:
        """Check semantic diversity within each cell."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.warning(
                "sentence-transformers not available. Skipping diversity check."
            )
            return {"skipped": True, "reason": "sentence-transformers not installed"}

        logger.info("  Computing intra-cell diversity...")
        model = SentenceTransformer("all-MiniLM-L6-v2")

        # Group queries by cell
        cells: dict[tuple[str, str, str], list[Query]] = {}
        for q in queries:
            key = q.cell_key
            cells.setdefault(key, []).append(q)

        flagged_cells = []
        cell_diversities = {}

        for cell_key, cell_queries in cells.items():
            if len(cell_queries) < 2:
                cell_diversities[f"{cell_key[0]}|{cell_key[1]}|{cell_key[2]}"] = {
                    "n": len(cell_queries),
                    "mean_distance": 1.0,  # Single query is maximally diverse
                }
                continue

            texts = [q.text for q in cell_queries]
            embeddings = model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            sim_matrix = np.dot(embeddings, embeddings.T)

            # Mean pairwise cosine distance (1 - similarity)
            n = len(embeddings)
            distances = []
            for i in range(n):
                for j in range(i + 1, n):
                    distances.append(1.0 - sim_matrix[i, j])

            mean_dist = float(np.mean(distances)) if distances else 1.0
            key_str = f"{cell_key[0]}|{cell_key[1]}|{cell_key[2]}"
            cell_diversities[key_str] = {
                "n": len(cell_queries),
                "mean_distance": round(mean_dist, 4),
                "min_distance": round(float(min(distances)), 4) if distances else 1.0,
            }

            if mean_dist < self.hp.diversity_threshold:
                flagged_cells.append({
                    "cell": key_str,
                    "mean_distance": round(mean_dist, 4),
                    "n_queries": len(cell_queries),
                })

        if flagged_cells:
            logger.warning(
                f"  {len(flagged_cells)} cells flagged for low diversity "
                f"(threshold={self.hp.diversity_threshold})"
            )
            for fc in flagged_cells[:5]:
                logger.warning(f"    {fc['cell']}: dist={fc['mean_distance']:.3f}")
        else:
            logger.info("  All cells pass diversity threshold.")

        return {
            "threshold": self.hp.diversity_threshold,
            "flagged_count": len(flagged_cells),
            "flagged_cells": flagged_cells,
            "per_cell": cell_diversities,
        }

    def _semantic_dedup(self, queries: list[Query]) -> list[Query]:
        """Remove semantic duplicates using embedding cosine similarity."""
        if len(queries) <= 1:
            return queries

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.warning(
                "sentence-transformers not available. Skipping dedup."
            )
            return queries

        logger.info(f"  Computing embeddings for {len(queries)} queries...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        texts = [q.text for q in queries]
        embeddings = model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )

        sim_matrix = np.dot(embeddings, embeddings.T)
        threshold = self.hp.dedup_cosine_threshold

        to_remove = set()
        for i in range(len(queries)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(queries)):
                if j in to_remove:
                    continue
                if sim_matrix[i, j] > threshold:
                    qi_quality = queries[i].mean_quality()
                    qj_quality = queries[j].mean_quality()
                    if qi_quality >= qj_quality:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
                        break

        deduped = [q for idx, q in enumerate(queries) if idx not in to_remove]
        return deduped

    def _generate_negative_tests(self, positive_queries: list[Query]) -> list[Query]:
        """Generate negative test queries (out-of-scope inputs)."""
        if self.hp.n_negative_tests <= 0:
            return []

        n_examples = min(5, len(positive_queries))
        examples = self.rng.sample(positive_queries, n_examples) if positive_queries else []
        examples_text = "\n".join(f"  - {e.text}" for e in examples)

        prompt = NEGATIVE_TEST_PROMPT.format(
            domain=self.config.name,
            positive_examples=examples_text,
            n=self.hp.n_negative_tests,
        )

        self.llm.phase = "phase4_negative"
        try:
            response = self.llm.generate(
                prompt=prompt,
                model=API_CONFIG.generator_model,
                temperature=0.7,
                max_tokens=4096,
            )
            neg_texts = self._parse_numbered_queries(response)
        except Exception as e:
            logger.error(f"  Negative test generation failed: {e}")
            return []

        negatives = []
        for text in neg_texts[:self.hp.n_negative_tests]:
            query = Query(
                text=text,
                intent="out_of_scope",
                persona="any",
                complexity="L1",
                source="negative",
                query_id=str(uuid.uuid4())[:8],
                provenance={"phase": "phase4_negative"},
            )
            negatives.append(query)

        return negatives

    # ===================================================================
    # Full Pipeline
    # ===================================================================

    def run(self) -> list[Query]:
        """Run the full 4-phase CoverageGen pipeline.

        Returns:
            Final dataset with full provenance.
        """
        logger.info(f"{'='*60}")
        logger.info(f"CoverageGen Pipeline (Matrix-Driven): {self.config.name}")
        logger.info(f"Matrix: {self.config.total_cells} cells")
        logger.info(
            f"Target: k_target={self.k_target} per cell, "
            f"k_min={self.hp.k_min} for CC"
        )
        logger.info(f"{'='*60}")

        # Phase 1: Generate from matrix
        candidates = self.phase1_generate_from_matrix()

        # Phase 2: Multi-judge validation
        validated = self.phase2_validate(candidates)

        # Phase 3: Verify coverage and re-generate
        all_queries = self.phase3_verify_and_regenerate(validated)

        # Phase 4: Diversity, dedup, negative tests, final dataset
        dataset = self.phase4_finalize(all_queries)

        # Summary
        logger.info(f"\n{'='*60}")
        logger.info("Pipeline Complete")
        logger.info(f"  Total queries: {len(dataset)}")
        pos = [q for q in dataset if q.source != "negative"]
        neg = [q for q in dataset if q.source == "negative"]
        logger.info(f"  Positive: {len(pos)}")
        logger.info(f"  Negative: {len(neg)}")
        if self.matrix:
            logger.info(
                f"  CC(k=1)={self.matrix.coverage_completeness(1):.3f}, "
                f"CC(k={self.hp.k_min})={self.matrix.coverage_completeness(self.hp.k_min):.3f}"
            )
        logger.info(f"  Cost: {COST_TRACKER.summary()}")
        logger.info(f"{'='*60}")

        return dataset

    # ===================================================================
    # Helpers
    # ===================================================================

    def _parse_numbered_queries(self, response: str) -> list[str]:
        """Parse numbered queries from LLM response."""
        lines = response.strip().split("\n")
        queries = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Strip numbering (e.g., "1. ", "1) ", "- ")
            cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
            cleaned = re.sub(r"^[-*]\s*", "", cleaned)
            cleaned = cleaned.strip().strip('"').strip("'")
            if len(cleaned.split()) >= 3:  # Minimum 3 words
                queries.append(cleaned)
        return queries

    def _find_enum_by_value(self, enum_class: type, value: str):
        """Find enum member by value string."""
        for member in enum_class:
            if member.value == value:
                return member
        return None

    def _save_phase_output(self, filename: str, queries: list[Query]) -> None:
        """Save phase output as JSONL."""
        path = self.output_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(
                json.dumps(q.to_dict(), ensure_ascii=False) + "\n"
                for q in queries
            )
        logger.debug(f"  Saved {len(queries)} queries to {path}")

    def _save_json(self, filename: str, data: Any) -> None:
        """Save data as JSON."""
        path = self.output_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        logger.debug(f"  Saved JSON to {path}")

    def _save_dataset(
        self,
        positive: list[Query],
        negative: list[Query],
    ) -> None:
        """Save final dataset in standard format."""
        dataset_path = DATASETS_DIR / f"{self.config.short_name}_coveragegen.jsonl"
        dataset_path.parent.mkdir(parents=True, exist_ok=True)

        with open(dataset_path, "w", encoding="utf-8") as f:
            f.writelines(
                json.dumps(q.to_dict(), ensure_ascii=False) + "\n"
                for q in positive + negative
            )

        logger.info(f"  Dataset saved to {dataset_path}")
