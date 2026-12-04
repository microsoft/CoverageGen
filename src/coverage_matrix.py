"""Coverage matrix implementation for CoverageGen.

Implements the Intent x Persona x Complexity coverage matrix with:
- CC_k (coverage completeness) computation
- CU (coverage uniformity) computation
- Gap detection and priority scoring
- Heatmap visualization
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import HYPERPARAMS, DomainConfig, Hyperparams

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class Query:
    """A single evaluation query with full metadata."""
    text: str
    intent: str  # Enum value string
    persona: str  # Enum value string
    complexity: str  # Enum value string (L1/L2/L3)
    source: str = "seed"  # "seed", "generated", "negative"
    quality_scores: dict[str, float] = field(default_factory=dict)
    metadata_tags: dict[str, Any] = field(default_factory=dict)
    agreement_score: float = 0.0
    provenance: dict[str, Any] = field(default_factory=dict)
    query_id: str = ""

    @property
    def cell_key(self) -> tuple[str, str, str]:
        """Return the (intent, persona, complexity) cell key."""
        return (self.intent, self.persona, self.complexity)

    def mean_quality(self) -> float:
        """Mean across all quality dimensions."""
        if not self.quality_scores:
            return 0.0
        return sum(self.quality_scores.values()) / len(self.quality_scores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "intent": self.intent,
            "persona": self.persona,
            "complexity": self.complexity,
            "source": self.source,
            "quality_scores": self.quality_scores,
            "metadata_tags": self.metadata_tags,
            "agreement_score": self.agreement_score,
            "provenance": self.provenance,
            "query_id": self.query_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Query:
        return cls(
            text=d["text"],
            intent=d["intent"],
            persona=d["persona"],
            complexity=d["complexity"],
            source=d.get("source", "seed"),
            quality_scores=d.get("quality_scores", {}),
            metadata_tags=d.get("metadata_tags", {}),
            agreement_score=d.get("agreement_score", 0.0),
            provenance=d.get("provenance", {}),
            query_id=d.get("query_id", ""),
        )


@dataclass
class Gap:
    """A gap in the coverage matrix."""
    intent: str
    persona: str
    complexity: str
    current_count: int
    deficit: int
    priority: float

    @property
    def cell_key(self) -> tuple[str, str, str]:
        return (self.intent, self.persona, self.complexity)


# ---------------------------------------------------------------------------
# Coverage Matrix
# ---------------------------------------------------------------------------

class CoverageMatrix:
    """Intent x Persona x Complexity coverage matrix.

    Core data structure for CoverageGen. Tracks which cells are populated,
    detects gaps, and computes coverage metrics.

    Args:
        domain_config: Domain configuration defining the matrix dimensions.
        hyperparams: Pipeline hyperparameters (for k_min, priority weights).
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        hyperparams: Hyperparams | None = None,
    ):
        self.config = domain_config
        self.hp = hyperparams or HYPERPARAMS

        # Extract string values from enums for indexing
        self.intents = [i.value for i in domain_config.intents]
        self.personas = [p.value for p in domain_config.personas]
        self.complexities = [c.value for c in domain_config.complexities]

        # The matrix: maps (intent, persona, complexity) -> list of Query
        self._cells: dict[tuple[str, str, str], list[Query]] = defaultdict(list)

        # Intent importance and persona prevalence for priority scoring
        self._intent_importance: dict[str, float] = {
            e.value: domain_config.intent_importance.get(e, 0.5)
            for e in domain_config.intents
        }
        self._persona_prevalence: dict[str, float] = {
            e.value: domain_config.persona_prevalence.get(e, 0.5)
            for e in domain_config.personas
        }

    @property
    def total_cells(self) -> int:
        return len(self.intents) * len(self.personas) * len(self.complexities)

    @property
    def total_queries(self) -> int:
        return sum(len(queries) for queries in self._cells.values())

    # ----- Population -----

    def add_query(self, query: Query) -> bool:
        """Add a query to the matrix. Returns True if the cell key is valid."""
        i, p, c = query.intent, query.persona, query.complexity
        if i not in self.intents or p not in self.personas or c not in self.complexities:
            logger.warning(
                f"Query cell ({i}, {p}, {c}) is outside matrix dimensions. Skipping."
            )
            return False
        self._cells[(i, p, c)].append(query)
        return True

    def add_queries(self, queries: list[Query]) -> int:
        """Add multiple queries. Returns count of successfully added."""
        return sum(1 for q in queries if self.add_query(q))

    def get_cell(self, intent: str, persona: str, complexity: str) -> list[Query]:
        """Get all queries in a specific cell."""
        return self._cells.get((intent, persona, complexity), [])

    def get_all_queries(self) -> list[Query]:
        """Get all queries across all cells."""
        all_queries = []
        for queries in self._cells.values():
            all_queries.extend(queries)
        return all_queries

    # ----- Coverage Metrics -----

    def coverage_completeness(self, k: int = 1) -> float:
        """Compute CC_k: fraction of cells with >= k queries.

        CC_k(D) = |{cells with >= k queries}| / |total cells|
        """
        filled = sum(
            1
            for i in self.intents
            for p in self.personas
            for c in self.complexities
            if len(self._cells.get((i, p, c), [])) >= k
        )
        return filled / self.total_cells if self.total_cells > 0 else 0.0

    def coverage_uniformity(self) -> float:
        """Compute CU: 1 - coefficient of variation of cell counts.

        CU(D) = 1 - std(cell_counts) / mean(cell_counts)
        Only considers cells with at least 1 query.
        """
        counts = [
            len(self._cells.get((i, p, c), []))
            for i in self.intents
            for p in self.personas
            for c in self.complexities
            if len(self._cells.get((i, p, c), [])) > 0
        ]
        if not counts:
            return 0.0
        mean = np.mean(counts)
        if mean == 0:
            return 0.0
        std = np.std(counts)
        return float(1.0 - std / mean)

    def cell_counts(self) -> dict[tuple[str, str, str], int]:
        """Return count per cell."""
        counts = {}
        for i in self.intents:
            for p in self.personas:
                for c in self.complexities:
                    counts[(i, p, c)] = len(self._cells.get((i, p, c), []))
        return counts

    # ----- Gap Detection -----

    def find_gaps(self, k_min: int | None = None) -> list[Gap]:
        """Find cells with fewer than k_min queries, sorted by priority (descending).

        Priority = w_I * importance(intent) + w_P * prevalence(persona) + w_deficit * deficit

        Args:
            k_min: Minimum queries per cell. Defaults to hyperparams.k_min.

        Returns:
            List of Gap objects sorted by priority (highest first).
        """
        k = k_min if k_min is not None else self.hp.k_min
        gaps = []

        for i in self.intents:
            for p in self.personas:
                for c in self.complexities:
                    count = len(self._cells.get((i, p, c), []))
                    if count < k:
                        deficit = k - count
                        importance = self._intent_importance.get(i, 0.5)
                        prevalence = self._persona_prevalence.get(p, 0.5)
                        priority = (
                            self.hp.alpha * importance
                            + self.hp.beta * prevalence
                            + self.hp.gamma * deficit
                        )
                        gaps.append(Gap(
                            intent=i,
                            persona=p,
                            complexity=c,
                            current_count=count,
                            deficit=deficit,
                            priority=priority,
                        ))

        gaps.sort(key=lambda g: g.priority, reverse=True)
        return gaps

    def find_nearest_populated_cell(
        self,
        intent: str,
        persona: str,
        complexity: str,
    ) -> tuple[str, str, str] | None:
        """Find the nearest populated cell using the distance metric.

        d((i,p,c), (i',p',c')) = alpha * 1[i!=i'] + beta * 1[p!=p'] + gamma * |c-c'|

        Prefers cells sharing the target intent. Returns None if no cells are populated.
        """
        complexity_idx = {c: idx for idx, c in enumerate(self.complexities)}
        target_c_idx = complexity_idx.get(complexity, 0)

        best_cell = None
        best_dist = float("inf")

        for (ci, cp, cc), queries in self._cells.items():
            if not queries:
                continue
            other_c_idx = complexity_idx.get(cc, 0)
            dist = (
                self.hp.alpha * (1 if ci != intent else 0)
                + self.hp.beta * (1 if cp != persona else 0)
                + self.hp.gamma * abs(target_c_idx - other_c_idx)
            )
            if dist < best_dist:
                best_dist = dist
                best_cell = (ci, cp, cc)

        return best_cell

    def get_exemplars(
        self,
        intent: str,
        persona: str,
        complexity: str,
        n: int = 3,
    ) -> list[Query]:
        """Get the n highest-quality exemplar queries from the nearest populated cell.

        Helper for gap-filling prompts (not used by the default pipeline).
        """
        nearest = self.find_nearest_populated_cell(intent, persona, complexity)
        if nearest is None:
            return []

        cell_queries = self._cells.get(nearest, [])
        # Sort by mean quality (descending)
        sorted_queries = sorted(
            cell_queries,
            key=lambda q: q.mean_quality(),
            reverse=True,
        )
        return sorted_queries[:n]

    # ----- Analysis -----

    def gap_distribution(self, k_min: int | None = None) -> dict[str, dict[str, int]]:
        """Analyze which dimensions account for most gaps.

        Returns:
            {"intent": {intent_val: gap_count}, "persona": {...}, "complexity": {...}}
        """
        gaps = self.find_gaps(k_min)
        dist: dict[str, dict[str, int]] = {
            "intent": defaultdict(int),
            "persona": defaultdict(int),
            "complexity": defaultdict(int),
        }
        for gap in gaps:
            dist["intent"][gap.intent] += 1
            dist["persona"][gap.persona] += 1
            dist["complexity"][gap.complexity] += 1
        return {k: dict(v) for k, v in dist.items()}

    def coverage_report(self, k_min: int | None = None) -> dict[str, Any]:
        """Generate a comprehensive coverage report."""
        k = k_min if k_min is not None else self.hp.k_min
        gaps = self.find_gaps(k)

        return {
            "domain": self.config.name,
            "dimensions": {
                "intents": len(self.intents),
                "personas": len(self.personas),
                "complexities": len(self.complexities),
                "total_cells": self.total_cells,
            },
            "queries": {
                "total": self.total_queries,
                "by_source": self._count_by_source(),
            },
            "coverage": {
                f"CC_{t}": self.coverage_completeness(t)
                for t in self.hp.k_eval_thresholds
            },
            "coverage_uniformity": self.coverage_uniformity(),
            "gaps": {
                "count": len(gaps),
                "total_deficit": sum(g.deficit for g in gaps),
                "distribution": self.gap_distribution(k),
                "top_priority": [
                    {
                        "cell": g.cell_key,
                        "deficit": g.deficit,
                        "priority": round(g.priority, 3),
                    }
                    for g in gaps[:10]
                ],
            },
        }

    def _count_by_source(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for queries in self._cells.values():
            for q in queries:
                counts[q.source] += 1
        return dict(counts)

    def save(self, path: str | Path) -> None:
        """Save matrix state to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "domain": self.config.short_name,
            "dimensions": {
                "intents": self.intents,
                "personas": self.personas,
                "complexities": self.complexities,
            },
            "queries": [q.to_dict() for q in self.get_all_queries()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Matrix saved to {path} ({self.total_queries} queries)")

    @classmethod
    def load(cls, path: str | Path, domain_config: DomainConfig) -> CoverageMatrix:
        """Load matrix state from JSON."""
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        matrix = cls(domain_config)
        for qd in data.get("queries", []):
            query = Query.from_dict(qd)
            matrix.add_query(query)

        logger.info(f"Matrix loaded from {path} ({matrix.total_queries} queries)")
        return matrix
