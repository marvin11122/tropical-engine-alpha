#!/usr/bin/env python3
"""
TROPICAL RUNTIME Ω — Tropical Consensus Validator (Section 5)

Not just a max-plus path finder. It shows:
  1. WHY the path was chosen (edge-by-edge 4D breakdown)
  2. Which claims contradict each other (translation vs logical)
  3. Which claims have insufficient evidence
  4. All four dimensions separately measurable

Usage:
    python consensus/validator.py <research_report.jsonl> [output.json]

Reads claims from a Research Fabric JSONL report, builds the consensus
graph, runs tropical max-plus path finding, and emits a validation report.
"""

import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from consensus.graph import ConsensusGraph, compute_edge_dimensions
from consensus.path import find_best_path
from consensus.report import build_report, ContradictionDetail
from research.research_fabric import ResearchClaim, SourceType, ValidationState


def load_claims_from_jsonl(path: Path) -> list[ResearchClaim]:
    """Load ResearchClaim objects from a research JSONL report."""
    claims = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") != "research_claim":
                continue
            claims.append(ResearchClaim(
                claim=obj["claim"],
                source_url=obj["source_url"],
                source_title=obj["source_title"],
                source_type=SourceType(obj["source_type"]),
                retrieved_at=obj["retrieved_at"],
                confidence=obj["confidence"],
                supporting_excerpt=obj.get("supporting_excerpt"),
                validation=ValidationState(obj.get("validation", "Unverified")),
            ))
    return claims


def load_contradictions_from_jsonl(path: Path) -> list[dict]:
    """Load contradiction records from a research JSONL report."""
    contradictions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") == "contradiction":
                contradictions.append(obj)
    return contradictions


def run_validation(
    jsonl_path: Path,
    output_path: Optional[Path] = None,
    alpha: float = 0.4,
    beta: float = 0.3,
    gamma: float = 0.2,
    delta: float = 0.1,
) -> None:
    """Run the full consensus validation pipeline."""

    # 1. Load claims
    claims = load_claims_from_jsonl(jsonl_path)
    print(f"[Validator] Loaded {len(claims)} claims from {jsonl_path}")

    if len(claims) < 2:
        print("[Validator] Warning: fewer than 2 claims. No path possible.")
        return

    # 2. Load contradictions from research fabric
    contradictions = load_contradictions_from_jsonl(jsonl_path)
    print(f"[Validator] Loaded {len(contradictions)} contradiction records")

    # 3. Build consensus graph
    graph = ConsensusGraph(
        claims=claims,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta,
    )

    n = len(claims)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dims = compute_edge_dimensions(claims[i], claims[j])
            graph.add_edge(i, j, dims)

    print(f"[Validator] Graph built: {n} nodes, {len(graph.edges)} edges")

    # 4. Find best tropical path
    result = find_best_path(graph, start=0, end=n - 1)
    print(f"[Validator] Best path: {' -> '.join(map(str, result.path))}")
    print(f"[Validator] Total weight: {result.total_weight:.4f}")
    print(f"[Validator] Warnings: {len(result.warnings)}")
    for w in result.warnings:
        print(f"  - {w}")

    # 5. Build validation report
    report = build_report(
        query=jsonl_path.stem,
        graph=graph,
        result=result,
        contradictions_from_compare=contradictions,
    )

    # 6. Output
    report.print_human()

    if output_path:
        report.to_jsonl(output_path)
        print(f"\n[Validator] Report written to: {output_path}")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: validator.py <research_report.jsonl> [output.json]")
        sys.exit(1)

    jsonl_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    run_validation(jsonl_path, output_path)


if __name__ == "__main__":
    main()