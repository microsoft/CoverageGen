"""Run the CoverageGen pipeline on any domain (tooluse, codegen, ragqa).

Usage:
    python scripts/run_domain.py --domain codegen
    python scripts/run_domain.py --domain ragqa
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ALL_DOMAINS,
    HYPERPARAMS,
    Hyperparams,
    ensure_dirs,
    get_domain_config,
)
from src.coverage_matrix import CoverageMatrix, Query
from src.coveragegen import CoverageGen, ValidatedQuery
from src.llm_client import COST_TRACKER, LLMClient
from src.multijudge import MultiJudge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True,
                        choices=list(ALL_DOMAINS.keys()),
                        help="Domain: tooluse, codegen, ragqa")
    parser.add_argument("--k-target", type=int, default=3,
                        help="Candidates per cell")
    parser.add_argument("--delay", type=float, default=12.0,
                        help="Seconds between API calls")
    parser.add_argument("--max-rounds", type=int, default=3,
                        help="Max re-generation rounds")
    args = parser.parse_args()

    domain_config = get_domain_config(args.domain)
    output_dir = Path(__file__).parent / "output" / f"{args.domain}_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(output_dir / "experiment.log"), mode="a"),
        ],
    )
    log = logging.getLogger("run_domain")

    log.info("=" * 60)
    log.info(f"CoverageGen: {domain_config.name}")
    log.info("=" * 60)
    log.info(f"  Matrix: {domain_config.n_intents} x {domain_config.n_personas} x "
             f"{domain_config.n_complexities} = {domain_config.total_cells} cells")
    log.info(f"  Target: {args.k_target} candidates per cell = "
             f"{domain_config.total_cells * args.k_target} total")
    log.info(f"  Delay: {args.delay}s, Max rounds: {args.max_rounds}")
    log.info("")

    t0 = time.time()

    # Set up pipeline with extra delay for rate limiting
    HYPERPARAMS.k_min = 1  # CC(k=1) goal
    judge = MultiJudge(
        models=["GPT-5.4 Reasoning", "Claude Sonnet 4.6"],
        n_judges=2,
    )
    pipeline = CoverageGen(
        domain_config=domain_config,
        multi_judge=judge,
        k_target=args.k_target,
        delay_between_calls=args.delay,
        output_dir=output_dir,
    )

    # Phase 1
    log.info("PHASE 1: Generate candidates from matrix")
    candidates = pipeline.phase1_generate_from_matrix()
    log.info(f"Phase 1 complete: {len(candidates)} candidates")

    # Phase 2
    log.info("PHASE 2: Multi-judge validation")
    validated = pipeline.phase2_validate(candidates)
    log.info(f"Phase 2 complete: {len(validated)} accepted")

    # Phase 3
    log.info("PHASE 3: Coverage verification & re-generation")
    all_queries = pipeline.phase3_verify_and_regenerate(max_rounds=args.max_rounds)
    log.info(f"Phase 3 complete: {len(all_queries)} total queries")

    # Phase 4
    log.info("PHASE 4: Diversity & finalization")
    dataset = pipeline.phase4_finalize(all_queries)
    log.info(f"Phase 4 complete: final dataset")

    # Final coverage
    final_matrix = CoverageMatrix(domain_config)
    final_matrix.add_queries(all_queries)
    cc_k1 = final_matrix.coverage_completeness(1)
    cc_k3 = final_matrix.coverage_completeness(3)

    elapsed = time.time() - t0
    summary = {
        "domain": args.domain,
        "domain_name": domain_config.name,
        "total_cells": domain_config.total_cells,
        "candidates_generated": len(candidates),
        "phase2_accepted": len(validated),
        "total_queries": len(all_queries),
        "cc_k1": cc_k1,
        "cc_k3": cc_k3,
        "filled_cells": int(cc_k1 * domain_config.total_cells),
        "cost_usd": COST_TRACKER.total_cost,
        "api_calls": COST_TRACKER.total_calls,
        "elapsed_min": elapsed / 60,
    }
    with open(output_dir / "experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("=" * 60)
    log.info("EXPERIMENT COMPLETE")
    log.info(f"  Domain: {domain_config.name}")
    log.info(f"  CC(k=1): {cc_k1:.3f} ({summary['filled_cells']}/{domain_config.total_cells})")
    log.info(f"  CC(k=3): {cc_k3:.3f}")
    log.info(f"  Total queries: {len(all_queries)}")
    log.info(f"  Cost: ${COST_TRACKER.total_cost:.2f}")
    log.info(f"  Time: {elapsed/60:.1f} min")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
