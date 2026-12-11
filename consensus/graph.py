#!/usr/bin/env python3
"""
TROPICAL RUNTIME Ω — Consensus Graph (Section 5)

Builds a weighted directed graph over ResearchClaim nodes.
Edges carry four separate, measurable dimensions:

  s_ij : semantic equivalence
  e_ij : evidence quality
  l_ij : logical compatibility
  c_ij : contradiction measure

Edge weight (tropical cost to traverse):

    w_ij = alpha * s_ij + beta * e_ij + gamma * l_ij - delta * c_ij

All four dimensions remain separately stored and auditable.
A single aggregated score never hides their differences.

Special values:
  -inf : impossible connection (edge does not exist)
  finite negative : allowed but undesirable connection
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from research.research_fabric import ResearchClaim, ValidationState


@dataclass(frozen=True)
class EdgeDimensions:
    """Four separately measurable edge dimensions."""
    semantic: float        # s_ij : semantic equivalence (0..1)
    evidence: float        # e_ij : evidence quality (0..1)
    logical: float         # l_ij : logical compatibility (0..1)
    contradiction: float   # c_ij : contradiction measure (0..1)


@dataclass(frozen=True)
class Edge:
    """Directed edge i -> j with 4D dimensions and aggregated weight."""
    src: int
    dst: int
    dims: EdgeDimensions
    weight: float  # aggregated tropical cost

    def __post_init__(self) -> None:
        if math.isnan(self.weight):
            raise ValueError("Edge weight must not be NaN")


@dataclass
class ConsensusGraph:
    """Weighted directed graph over claim indices."""

    claims: list[ResearchClaim]
    edges: dict[tuple[int, int], Edge] = field(default_factory=dict)
    alpha: float = 0.4   # weight for semantic equivalence
    beta: float = 0.3    # weight for evidence quality
    gamma: float = 0.2   # weight for logical compatibility
    delta: float = 0.1   # weight for contradiction penalty

    def edge_weight(self, dims: EdgeDimensions) -> float:
        """Aggregate 4D dimensions into a single tropical edge weight.

        Higher weight = better connection (preferred path).
        -inf means impossible connection.
        """
        return (
            self.alpha * dims.semantic
            + self.beta * dims.evidence
            + self.gamma * dims.logical
            - self.delta * dims.contradiction
        )

    def add_edge(self, i: int, j: int, dims: EdgeDimensions) -> None:
        if i == j:
            return  # no self-loops
        weight = self.edge_weight(dims)
        self.edges[(i, j)] = Edge(i, j, dims, weight)

    def get_edge(self, i: int, j: int) -> Optional[Edge]:
        return self.edges.get((i, j))

    def adjacency_matrix(self) -> list[list[float]]:
        """Return dense weight matrix (n×n). -inf for missing edges."""
        n = len(self.claims)
        neg_inf = float("-inf")
        matrix = [[neg_inf] * n for _ in range(n)]
        for (i, j), edge in self.edges.items():
            matrix[i][j] = edge.weight
        return matrix


def compute_edge_dimensions(
    ci: ResearchClaim,
    cj: ResearchClaim,
) -> EdgeDimensions:
    """Compute the four edge dimensions between two claims.

    All values are deterministic heuristics. No AI guessing.
    Each dimension stays separately measurable.
    """
    # --- s_ij : semantic equivalence ---
    # Simple heuristic: shared significant words + length similarity
    words_i = set(ci.claim.lower().split())
    words_j = set(cj.claim.lower().split())
    if words_i and words_j:
        overlap = len(words_i & words_j) / len(words_i | words_j)
    else:
        overlap = 0.0
    semantic = min(1.0, overlap * 2.0)  # scale up modestly

    # --- e_ij : evidence quality ---
    # Combine source confidence + validation state
    src_conf = ci.confidence * cj.confidence
    val_bonus = 0.0
    if ci.validation == ValidationState.SUPPORTED:
        val_bonus += 0.1
    if cj.validation == ValidationState.SUPPORTED:
        val_bonus += 0.1
    evidence = min(1.0, src_conf + val_bonus)

    # --- l_ij : logical compatibility ---
    # Claims from same source type are more compatible
    same_type = 1.0 if ci.source_type == cj.source_type else 0.6
    # AI-generated claims are less logically reliable
    ai_penalty = 0.0
    if ci.source_type == __import__("research.research_fabric", fromlist=["SourceType"]).SourceType.AI_GENERATED:
        ai_penalty += 0.2
    if cj.source_type == __import__("research.research_fabric", fromlist=["SourceType"]).SourceType.AI_GENERATED:
        ai_penalty += 0.2
    logical = max(0.0, min(1.0, same_type - ai_penalty))

    # --- c_ij : contradiction measure ---
    # Simple heuristic: conflicting numbers in same unit
    import re
    nums_i = re.findall(r'(\d+(?:\.\d+)?)\s*(GB/s|MB/s|GB|MB|ms|µs|ns|°C|%)', ci.claim)
    nums_j = re.findall(r'(\d+(?:\.\d+)?)\s*(GB/s|MB/s|GB|MB|ms|µs|ns|°C|%)', cj.claim)
    contradiction = 0.0
    for vi, ui in nums_i:
        for vj, uj in nums_j:
            if ui == uj:
                ratio = max(float(vi), float(vj)) / max(min(float(vi), float(vj)), 1e-9)
                if ratio > 3.0:
                    contradiction = max(contradiction, 0.8)
                elif ratio > 1.5:
                    contradiction = max(contradiction, 0.4)

    return EdgeDimensions(
        semantic=semantic,
        evidence=evidence,
        logical=logical,
        contradiction=contradiction,
    )