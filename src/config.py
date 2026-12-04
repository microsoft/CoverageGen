"""Experiment configuration for CoverageGen.

Defines all 3 domains with their taxonomies (Intent x Persona x Complexity),
API endpoint configs, hyperparameters, and quality thresholds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
TAXONOMY_DIR = PROJECT_ROOT / "taxonomies"
CONFIG_DIR = PROJECT_ROOT / "config"
DATASETS_DIR = OUTPUT_DIR / "datasets"


# ===================================================================
# Domain A: Tool-Use (ToolBench)
# ===================================================================

class ToolUseIntent(str, Enum):
    """8 intent categories for tool-use agents (ToolBench)."""
    QUERY = "query"
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    AGGREGATE = "aggregate"
    MONITOR = "monitor"
    CONFIGURE = "configure"
    AUTOMATE = "automate"


TOOLUSE_INTENT_DESCRIPTIONS = {
    ToolUseIntent.QUERY: "Retrieve information from an API (e.g., 'Get the current stock price of TSLA')",
    ToolUseIntent.CREATE: "Create a new resource via API (e.g., 'Create a new calendar event for Friday')",
    ToolUseIntent.UPDATE: "Modify an existing resource (e.g., 'Update the shipping address on order #1234')",
    ToolUseIntent.DELETE: "Remove a resource (e.g., 'Cancel my subscription to the premium plan')",
    ToolUseIntent.AGGREGATE: "Combine data from multiple API endpoints (e.g., 'Compare weather across 5 cities')",
    ToolUseIntent.MONITOR: "Set up ongoing tracking (e.g., 'Alert me when Bitcoin drops below $50K')",
    ToolUseIntent.CONFIGURE: "Adjust system settings (e.g., 'Change the default notification preferences')",
    ToolUseIntent.AUTOMATE: "Create conditional multi-step workflows (e.g., 'When a new email arrives from my manager, create a task in my todo list')",
}

# Importance weights for gap-filling priority (higher = more important)
TOOLUSE_INTENT_IMPORTANCE = {
    ToolUseIntent.QUERY: 1.0,
    ToolUseIntent.CREATE: 0.9,
    ToolUseIntent.UPDATE: 0.8,
    ToolUseIntent.DELETE: 0.7,
    ToolUseIntent.AGGREGATE: 0.85,
    ToolUseIntent.MONITOR: 0.6,
    ToolUseIntent.CONFIGURE: 0.5,
    ToolUseIntent.AUTOMATE: 0.95,  # High failure rate, critical to test
}


class ToolUsePersona(str, Enum):
    """3 personas for tool-use agents."""
    DEVELOPER = "developer"
    BUSINESS_ANALYST = "business_analyst"
    END_USER = "end_user"


TOOLUSE_PERSONA_DESCRIPTIONS = {
    ToolUsePersona.DEVELOPER: (
        "A software developer who is comfortable with API terminology, expects structured "
        "responses (JSON, code snippets), uses precise technical language, and often references "
        "specific endpoints, parameters, or HTTP methods."
    ),
    ToolUsePersona.BUSINESS_ANALYST: (
        "A data-focused business analyst who prefers natural language over technical jargon, "
        "expects tabular or chart-style outputs, frames requests in terms of business metrics "
        "and KPIs, and often needs data aggregation or comparison."
    ),
    ToolUsePersona.END_USER: (
        "A non-technical end user who makes simple, task-oriented requests using everyday "
        "language, expects plain-language guidance, may not know the underlying API structure, "
        "and prefers step-by-step help."
    ),
}

TOOLUSE_PERSONA_PREVALENCE = {
    ToolUsePersona.DEVELOPER: 0.4,
    ToolUsePersona.BUSINESS_ANALYST: 0.35,
    ToolUsePersona.END_USER: 0.25,
}


# ===================================================================
# Domain B: Code Generation (MBPP/HumanEval)
# ===================================================================

class CodeGenIntent(str, Enum):
    """10 intent categories for code generation."""
    STRING_MANIPULATION = "string_manipulation"
    ARRAY_LIST_PROCESSING = "array_list_processing"
    SORTING_SEARCHING = "sorting_searching"
    GRAPH_ALGORITHMS = "graph_algorithms"
    DYNAMIC_PROGRAMMING = "dynamic_programming"
    MATHEMATICAL_COMPUTATION = "mathematical_computation"
    IO_PROCESSING = "io_processing"
    DATA_STRUCTURE_IMPL = "data_structure_implementation"
    RECURSION = "recursion"
    OOP_DESIGN = "oop_design"


CODEGEN_INTENT_DESCRIPTIONS = {
    CodeGenIntent.STRING_MANIPULATION: "Tasks involving string parsing, formatting, pattern matching, or transformation",
    CodeGenIntent.ARRAY_LIST_PROCESSING: "Tasks involving array/list traversal, filtering, mapping, or reduction",
    CodeGenIntent.SORTING_SEARCHING: "Sorting algorithms, binary search, or search-related data operations",
    CodeGenIntent.GRAPH_ALGORITHMS: "Graph traversal (BFS/DFS), shortest path, connected components, or tree operations",
    CodeGenIntent.DYNAMIC_PROGRAMMING: "Problems requiring memoization, tabulation, or optimal substructure decomposition",
    CodeGenIntent.MATHEMATICAL_COMPUTATION: "Number theory, combinatorics, geometry, or numerical computation tasks",
    CodeGenIntent.IO_PROCESSING: "File I/O, stream processing, parsing structured inputs (CSV, JSON, XML)",
    CodeGenIntent.DATA_STRUCTURE_IMPL: "Implementing custom data structures (stacks, queues, heaps, tries, hash maps)",
    CodeGenIntent.RECURSION: "Problems best solved with recursive approaches or divide-and-conquer strategies",
    CodeGenIntent.OOP_DESIGN: "Object-oriented design patterns, class hierarchies, encapsulation, and polymorphism",
}

CODEGEN_INTENT_IMPORTANCE = {
    CodeGenIntent.STRING_MANIPULATION: 0.7,
    CodeGenIntent.ARRAY_LIST_PROCESSING: 0.8,
    CodeGenIntent.SORTING_SEARCHING: 0.85,
    CodeGenIntent.GRAPH_ALGORITHMS: 0.9,
    CodeGenIntent.DYNAMIC_PROGRAMMING: 0.95,
    CodeGenIntent.MATHEMATICAL_COMPUTATION: 0.75,
    CodeGenIntent.IO_PROCESSING: 0.6,
    CodeGenIntent.DATA_STRUCTURE_IMPL: 0.85,
    CodeGenIntent.RECURSION: 0.8,
    CodeGenIntent.OOP_DESIGN: 0.7,
}


class CodeGenPersona(str, Enum):
    """4 personas for code generation."""
    CS_STUDENT = "cs_student"
    COMPETITIVE_PROGRAMMER = "competitive_programmer"
    SOFTWARE_ENGINEER = "software_engineer"
    DATA_SCIENTIST = "data_scientist"


CODEGEN_PERSONA_DESCRIPTIONS = {
    CodeGenPersona.CS_STUDENT: (
        "An undergraduate CS student learning algorithms and data structures. Uses textbook "
        "terminology, may be unsure of exact function signatures, asks for explanations "
        "alongside code, and typically works with simple inputs and outputs."
    ),
    CodeGenPersona.COMPETITIVE_PROGRAMMER: (
        "An experienced competitive programmer who values time/space complexity, uses concise "
        "variable names, expects optimal solutions, references contest-style problem patterns "
        "(e.g., 'sliding window', 'segment tree'), and works with edge cases."
    ),
    CodeGenPersona.SOFTWARE_ENGINEER: (
        "A professional software engineer who prioritizes clean code, proper error handling, "
        "type hints, documentation, and maintainability. Expects production-ready code with "
        "tests and follows best practices (SOLID, DRY)."
    ),
    CodeGenPersona.DATA_SCIENTIST: (
        "A data scientist who works primarily with pandas, numpy, and scientific computing. "
        "Frames problems in terms of data transformations, prefers vectorized operations, "
        "and often needs to process structured data or build data pipelines."
    ),
}

CODEGEN_PERSONA_PREVALENCE = {
    CodeGenPersona.CS_STUDENT: 0.3,
    CodeGenPersona.COMPETITIVE_PROGRAMMER: 0.15,
    CodeGenPersona.SOFTWARE_ENGINEER: 0.35,
    CodeGenPersona.DATA_SCIENTIST: 0.2,
}


# ===================================================================
# Domain C: RAG/QA (NQ/HotpotQA)
# ===================================================================

class RAGQAIntent(str, Enum):
    """7 intent categories for RAG/QA."""
    FACTOID = "factoid"
    LIST = "list"
    COMPARISON = "comparison"
    CAUSAL = "causal"
    TEMPORAL = "temporal"
    MULTI_HOP = "multi_hop"
    PROCEDURAL = "procedural"


RAGQA_INTENT_DESCRIPTIONS = {
    RAGQAIntent.FACTOID: "Simple factual questions with a single definitive answer (e.g., 'What is the capital of France?')",
    RAGQAIntent.LIST: "Questions requiring a list of items as the answer (e.g., 'What are the three largest oceans?')",
    RAGQAIntent.COMPARISON: "Questions comparing two or more entities along some dimension (e.g., 'How does Python differ from Java in memory management?')",
    RAGQAIntent.CAUSAL: "Questions asking for cause-and-effect explanations (e.g., 'Why did the Roman Empire fall?')",
    RAGQAIntent.TEMPORAL: "Questions involving time, sequences, or chronological reasoning (e.g., 'What happened after the Treaty of Versailles?')",
    RAGQAIntent.MULTI_HOP: "Questions requiring synthesis from multiple information sources or reasoning steps (e.g., 'Who was president when the company that makes the iPhone was founded?')",
    RAGQAIntent.PROCEDURAL: "Questions asking for step-by-step processes or how-to instructions (e.g., 'How do you set up a Python virtual environment?')",
}

RAGQA_INTENT_IMPORTANCE = {
    RAGQAIntent.FACTOID: 0.7,
    RAGQAIntent.LIST: 0.6,
    RAGQAIntent.COMPARISON: 0.8,
    RAGQAIntent.CAUSAL: 0.85,
    RAGQAIntent.TEMPORAL: 0.75,
    RAGQAIntent.MULTI_HOP: 0.95,
    RAGQAIntent.PROCEDURAL: 0.7,
}


class RAGQAPersona(str, Enum):
    """5 personas for RAG/QA."""
    STUDENT_RESEARCHER = "student_researcher"
    PROFESSIONAL_ANALYST = "professional_analyst"
    CASUAL_USER = "casual_user"
    DOMAIN_EXPERT = "domain_expert"
    NON_NATIVE_SPEAKER = "non_native_speaker"


RAGQA_PERSONA_DESCRIPTIONS = {
    RAGQAPersona.STUDENT_RESEARCHER: (
        "A graduate student conducting academic research. Uses formal language, asks detailed "
        "questions with specific scope, expects citations and evidence-based answers, and "
        "frames questions in terms of research methodology."
    ),
    RAGQAPersona.PROFESSIONAL_ANALYST: (
        "A professional analyst in business or policy. Asks focused, data-driven questions, "
        "expects quantified answers with context, needs actionable insights, and values "
        "precision over comprehensiveness."
    ),
    RAGQAPersona.CASUAL_USER: (
        "A general-knowledge curious person. Uses informal language, asks broad questions "
        "without domain-specific jargon, expects accessible explanations, and may ask "
        "follow-up questions based on initial understanding."
    ),
    RAGQAPersona.DOMAIN_EXPERT: (
        "A subject-matter expert testing the system's depth. Uses specialized vocabulary, "
        "asks nuanced questions with implicit domain knowledge, expects technically precise "
        "answers, and may probe edge cases."
    ),
    RAGQAPersona.NON_NATIVE_SPEAKER: (
        "A non-native English speaker. May use slightly atypical phrasing or word order, "
        "simpler vocabulary, occasional grammatical quirks, and more direct question formulations. "
        "The linguistic style should be authentic, not caricatured."
    ),
}

RAGQA_PERSONA_PREVALENCE = {
    RAGQAPersona.STUDENT_RESEARCHER: 0.25,
    RAGQAPersona.PROFESSIONAL_ANALYST: 0.2,
    RAGQAPersona.CASUAL_USER: 0.25,
    RAGQAPersona.DOMAIN_EXPERT: 0.15,
    RAGQAPersona.NON_NATIVE_SPEAKER: 0.15,
}


# ===================================================================
# Shared: Complexity Levels
# ===================================================================

class Complexity(str, Enum):
    """3 complexity levels shared across domains (with domain-specific meanings)."""
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


COMPLEXITY_DESCRIPTIONS = {
    "tooluse": {
        Complexity.L1: "Single API call with straightforward parameter mapping",
        Complexity.L2: "Sequential multi-API calls with parameter passing between calls",
        Complexity.L3: "Conditional branching, error handling, and multi-step orchestration",
    },
    "codegen": {
        Complexity.L1: "Single function using only standard library",
        Complexity.L2: "Multi-function solution with custom data structures",
        Complexity.L3: "Algorithm design with Big-O optimization constraints",
    },
    "ragqa": {
        Complexity.L1: "Single-hop factoid requiring one information source",
        Complexity.L2: "Multi-constraint filtering across several attributes",
        Complexity.L3: "Multi-hop reasoning with synthesis across multiple sources",
    },
}

# Anchor examples per complexity level per domain (for calibrating LLM judges)
COMPLEXITY_ANCHORS = {
    "tooluse": {
        Complexity.L1: [
            "What's the current weather in Seattle?",
            "Get the latest Bitcoin price in USD.",
            "Look up the shipping status for order #7742.",
        ],
        Complexity.L2: [
            "Find all flights from SFO to JFK next Friday, then check hotel availability near each airport for the same dates.",
            "Get the top 5 trending stocks today and fetch the last quarter earnings report for each.",
            "Look up my recent transactions, then categorize them by spending type and calculate totals.",
        ],
        Complexity.L3: [
            "When a new email arrives from my manager, check if it mentions a deadline. If so, create a calendar event and a task. If the deadline is within 24 hours, also send me a Slack notification.",
            "Monitor the S&P 500 and if it drops more than 2% in a day, sell my tech ETFs and buy treasury bonds, but only if my account balance is above $10K.",
            "Set up a workflow that checks inventory levels hourly. If any product drops below threshold, automatically reorder from the cheapest supplier, but skip suppliers with delivery times over 5 days.",
        ],
    },
    "codegen": {
        Complexity.L1: [
            "Write a function that checks if a string is a palindrome.",
            "Write a function to compute the factorial of a number.",
            "Write a function that reverses a list in place.",
        ],
        Complexity.L2: [
            "Implement a LRU cache with get and put operations using a doubly-linked list and hash map.",
            "Write a function that merges two sorted linked lists and a helper to convert between arrays and linked lists.",
            "Build a class that implements a priority queue using a binary heap with insert and extract-min operations.",
        ],
        Complexity.L3: [
            "Solve the traveling salesman problem for up to 20 cities using dynamic programming with bitmasks in O(2^n * n^2) time.",
            "Implement a suffix array construction algorithm in O(n log n) time and use it to find the longest repeated substring.",
            "Design a concurrent thread-safe rate limiter that supports both fixed-window and sliding-window algorithms with O(1) amortized time per request.",
        ],
    },
    "ragqa": {
        Complexity.L1: [
            "Who won the 2022 FIFA World Cup?",
            "What is the atomic number of gold?",
            "When was the Eiffel Tower built?",
        ],
        Complexity.L2: [
            "Which European countries have both a coastline on the Mediterranean and a population over 40 million?",
            "What Nobel Prize winners in Physics since 2010 were affiliated with US universities at the time of their award?",
            "List the programming languages created after 2000 that are statically typed and support garbage collection.",
        ],
        Complexity.L3: [
            "The company that acquired Instagram was founded by someone who attended which university, and what was that university's endowment at the time of the acquisition?",
            "Compare the GDP growth trajectories of countries that joined the EU after 2004 with those that were founding members, accounting for the 2008 financial crisis impact.",
            "How did the discovery of the Higgs boson change the predictions made by the physicist who first proposed the existence of quarks?",
        ],
    },
}


# ===================================================================
# Domain Configuration
# ===================================================================

@dataclass
class DomainConfig:
    """Configuration for a single evaluation domain."""
    name: str
    short_name: str  # Used for file naming: "tooluse", "codegen", "ragqa"
    intent_enum: type[Enum]
    persona_enum: type[Enum]
    complexity_enum: type[Enum] = Complexity
    intent_descriptions: dict[Enum, str] = field(default_factory=dict)
    persona_descriptions: dict[Enum, str] = field(default_factory=dict)
    complexity_descriptions: dict[Enum, str] = field(default_factory=dict)
    intent_importance: dict[Enum, float] = field(default_factory=dict)
    persona_prevalence: dict[Enum, float] = field(default_factory=dict)
    complexity_anchors: dict[Enum, list[str]] = field(default_factory=dict)

    @property
    def intents(self) -> list[Enum]:
        return list(self.intent_enum)

    @property
    def personas(self) -> list[Enum]:
        return list(self.persona_enum)

    @property
    def complexities(self) -> list[Enum]:
        return list(self.complexity_enum)

    @property
    def n_intents(self) -> int:
        return len(self.intents)

    @property
    def n_personas(self) -> int:
        return len(self.personas)

    @property
    def n_complexities(self) -> int:
        return len(self.complexities)

    @property
    def total_cells(self) -> int:
        return self.n_intents * self.n_personas * self.n_complexities

    @property
    def target_queries(self) -> int:
        """Target total queries (k_min * total_cells)."""
        return HYPERPARAMS.k_min * self.total_cells

    def describe(self) -> str:
        """Return a human-readable summary."""
        return (
            f"Domain: {self.name}\n"
            f"  Intents: {self.n_intents} ({', '.join(i.value for i in self.intents)})\n"
            f"  Personas: {self.n_personas} ({', '.join(p.value for p in self.personas)})\n"
            f"  Complexity: {self.n_complexities} levels\n"
            f"  Matrix: {self.n_intents} x {self.n_personas} x {self.n_complexities} = {self.total_cells} cells\n"
            f"  Target (k={HYPERPARAMS.k_min}): {self.target_queries} queries"
        )


# Pre-built domain configs
TOOLUSE_CONFIG = DomainConfig(
    name="Tool-Use (ToolBench)",
    short_name="tooluse",
    intent_enum=ToolUseIntent,
    persona_enum=ToolUsePersona,
    intent_descriptions=TOOLUSE_INTENT_DESCRIPTIONS,
    persona_descriptions=TOOLUSE_PERSONA_DESCRIPTIONS,
    complexity_descriptions=COMPLEXITY_DESCRIPTIONS["tooluse"],
    intent_importance=TOOLUSE_INTENT_IMPORTANCE,
    persona_prevalence=TOOLUSE_PERSONA_PREVALENCE,
    complexity_anchors=COMPLEXITY_ANCHORS["tooluse"],
)

CODEGEN_CONFIG = DomainConfig(
    name="Code Generation (MBPP/HumanEval)",
    short_name="codegen",
    intent_enum=CodeGenIntent,
    persona_enum=CodeGenPersona,
    intent_descriptions=CODEGEN_INTENT_DESCRIPTIONS,
    persona_descriptions=CODEGEN_PERSONA_DESCRIPTIONS,
    complexity_descriptions=COMPLEXITY_DESCRIPTIONS["codegen"],
    intent_importance=CODEGEN_INTENT_IMPORTANCE,
    persona_prevalence=CODEGEN_PERSONA_PREVALENCE,
    complexity_anchors=COMPLEXITY_ANCHORS["codegen"],
)

RAGQA_CONFIG = DomainConfig(
    name="RAG/QA (NQ/HotpotQA)",
    short_name="ragqa",
    intent_enum=RAGQAIntent,
    persona_enum=RAGQAPersona,
    intent_descriptions=RAGQA_INTENT_DESCRIPTIONS,
    persona_descriptions=RAGQA_PERSONA_DESCRIPTIONS,
    complexity_descriptions=COMPLEXITY_DESCRIPTIONS["ragqa"],
    intent_importance=RAGQA_INTENT_IMPORTANCE,
    persona_prevalence=RAGQA_PERSONA_PREVALENCE,
    complexity_anchors=COMPLEXITY_ANCHORS["ragqa"],
)

# HotpotQA, a fourth retrieval-style domain. Reuses the RAG/QA
# intent x persona x complexity taxonomy verbatim, which is itself the test of
# whether those axis definitions transfer. Not in ALL_DOMAINS, so `--domain
# all` is unaffected; opt in explicitly.
HOTPOTQA_CONFIG = DomainConfig(
    name="HotpotQA (multi-hop retrieval)",
    short_name="hotpotqa",
    intent_enum=RAGQAIntent,
    persona_enum=RAGQAPersona,
    intent_descriptions=RAGQA_INTENT_DESCRIPTIONS,
    persona_descriptions=RAGQA_PERSONA_DESCRIPTIONS,
    complexity_descriptions=COMPLEXITY_DESCRIPTIONS["ragqa"],
    intent_importance=RAGQA_INTENT_IMPORTANCE,
    persona_prevalence=RAGQA_PERSONA_PREVALENCE,
    complexity_anchors=COMPLEXITY_ANCHORS["ragqa"],
)

# FiQA, a second retrieval-style domain (financial Q&A), on the same
# taxonomy. HotpotQA probes multi-hop retrieval, FiQA probes vertical-domain
# retrieval. Not in ALL_DOMAINS; opt in explicitly.
FIQA_CONFIG = DomainConfig(
    name="FiQA (financial Q&A retrieval)",
    short_name="fiqa",
    intent_enum=RAGQAIntent,
    persona_enum=RAGQAPersona,
    intent_descriptions=RAGQA_INTENT_DESCRIPTIONS,
    persona_descriptions=RAGQA_PERSONA_DESCRIPTIONS,
    complexity_descriptions=COMPLEXITY_DESCRIPTIONS["ragqa"],
    intent_importance=RAGQA_INTENT_IMPORTANCE,
    persona_prevalence=RAGQA_PERSONA_PREVALENCE,
    complexity_anchors=COMPLEXITY_ANCHORS["ragqa"],
)

ALL_DOMAINS = {
    "tooluse": TOOLUSE_CONFIG,
    "codegen": CODEGEN_CONFIG,
    "ragqa": RAGQA_CONFIG,
}


# ===================================================================
# Hyperparameters
# ===================================================================

@dataclass
class Hyperparams:
    """Pipeline hyperparameters."""
    # Coverage
    k_min: int = 3  # Minimum queries per cell for CC_k = 1.0
    k_eval_thresholds: list[int] = field(default_factory=lambda: [1, 3, 5])

    # Quality thresholds (Phase 3)
    quality_threshold_naturalness: float = 3.0
    quality_threshold_relevance: float = 3.5
    quality_threshold_specificity: float = 3.0

    # Multi-judge (Phase 2 & 3)
    n_judges: int = 3

    # Gap filling (Phase 3)
    candidates_per_gap: int = 5
    exemplars_per_prompt: int = 3
    generation_temperature: float = 0.7
    judging_temperature: float = 0.0

    # Exemplar distance weights (Phase 3)
    alpha: float = 3.0  # Intent mismatch penalty
    beta: float = 2.0   # Persona mismatch penalty
    gamma: float = 1.0  # Complexity distance weight

    # Deduplication (Phase 4)
    dedup_cosine_threshold: float = 0.90

    # Diversity assurance (Phase 4)
    diversity_threshold: float = 0.3  # Minimum intra-cell mean pairwise cosine distance

    # Negative test generation (Phase 4)
    n_negative_tests: int = 50

    # Seed extraction (Phase 1)
    relevance_threshold_quantile: float = 0.5  # Start at median

    # Random seed for reproducibility
    random_seed: int = 42

    @property
    def quality_thresholds(self) -> dict[str, float]:
        return {
            "naturalness": self.quality_threshold_naturalness,
            "relevance": self.quality_threshold_relevance,
            "specificity": self.quality_threshold_specificity,
        }


HYPERPARAMS = Hyperparams()


# ===================================================================
# API Configuration
# ===================================================================

@dataclass
class APIConfig:
    """Configuration for LLM API access."""
    # The endpoint is configured entirely through the environment:
    #   LLM_API_KEY   - key for any OpenAI-compatible endpoint
    #   LLM_API_BASE  - base URL (default https://api.openai.com/v1)
    # See src/llm_client.py.

    # Model names, passed verbatim to the configured LLM endpoint
    judge_models: list[str] = field(default_factory=lambda: [
        "GPT-5.4 Reasoning",
        "Claude Sonnet 4.6",
        "GPT-5 Chat",
    ])
    generator_model: str = "GPT-5 Chat"
    embedding_model: str = "text-embedding-3-small"
    sbert_model: str = "all-MiniLM-L6-v2"

    # Rate limiting
    requests_per_minute: int = 10
    batch_size: int = 5
    retry_max: int = 5
    retry_delay: float = 15.0
    delay_between_calls: float = 6.0  # Seconds between sequential API calls


API_CONFIG = APIConfig()


# ===================================================================
# Cost Tracking
# ===================================================================

# Available models. Names are passed verbatim to the configured endpoint.
AVAILABLE_MODELS = {
    "GPT-5.4 Reasoning": {
        "type": "reasoning",
        "supports_temperature": False,
        "description": "GPT-5.4 reasoning model (strongest, no temp control)",
    },
    "GPT-5 Chat": {
        "type": "chat",
        "supports_temperature": True,
        "description": "GPT-5 chat model (supports temperature 0.0-1.0)",
    },
    "Claude Sonnet 4.6": {
        "type": "anthropic",
        "supports_temperature": True,
        "description": "Claude Sonnet 4.6 via the configured LLM endpoint",
    },
    "Claude Haiku 4.5": {
        "type": "anthropic",
        "supports_temperature": True,
        "description": "Claude Haiku 4.5 via the configured LLM endpoint",
    },
    # Third-judge slot: a non-OpenAI, non-Anthropic family, so that judge
    # agreement is not measured within a single vendor's model lineage.
    "DeepSeek-V3.2": {
        "type": "chat",
        "supports_temperature": True,
        "description": "DeepSeek-V3.2, third-family judge",
    },
}

# Approximate cost per 1K tokens by model (USD), approximate public list pricing
MODEL_COSTS_PER_1K = {
    "GPT-5.4 Reasoning": {"input": 0.005, "output": 0.02},
    "GPT-5 Chat": {"input": 0.0025, "output": 0.01},
    "Claude Sonnet 4.6": {"input": 0.003, "output": 0.015},
    "Claude Haiku 4.5": {"input": 0.001, "output": 0.005},
    # DeepSeek-V3.2 list rate is roughly $0.5/M input + $1.5/M output.
    "DeepSeek-V3.2": {"input": 0.0005, "output": 0.0015},
    "text-embedding-3-small": {"input": 0.00002, "output": 0.0},
}


# ===================================================================
# Utility
# ===================================================================

def get_domain_config(domain: str) -> DomainConfig:
    """Get domain configuration by short name."""
    domain = domain.lower().replace("-", "").replace("_", "")
    if domain in ALL_DOMAINS:
        return ALL_DOMAINS[domain]
    # Try fuzzy matching
    for key, config in ALL_DOMAINS.items():
        if domain in key or domain in config.name.lower():
            return config
    raise ValueError(
        f"Unknown domain '{domain}'. Available: {list(ALL_DOMAINS.keys())}"
    )


def ensure_dirs() -> None:
    """Create output directories if they don't exist."""
    for d in [OUTPUT_DIR, TAXONOMY_DIR, CONFIG_DIR, DATASETS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
