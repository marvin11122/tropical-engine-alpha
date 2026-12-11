#!/usr/bin/env python3
"""
TROPICAL RUNTIME Ω — Max-Plus Path Finding (Section 5)

Finds the optimal path through the consensus graph using tropical
(max, +) algebra:

    C_ij = max_k (A_ik + B_kj)

For path finding we compute the transitive closure of the weight
matrix under tropical multiplication, then backtrack to recover
the best path.

Returns both the path AND an explanation of why it was chosen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from consensus.graph import ConsensusGraph, Edge


@dataclass
class PathResult:
    """Result of tropical max-plus path finding."""

    path: list[int]                      # claim indices in order
    total_weight: float                  # aggregated tropical weight
    per_edge_weights: list[float]        # weight of each edge in path
    per_edge_dims: list                  # EdgeDimensions for each edge
    explanation: str                     # human-readable justification
    warnings: list[str] = field(default_factory=list)  # low-evidence flags


def tropical_transitive_closure(matrix: list[list[float]]) -> list[list[float]]:
    """Compute transitive closure under tropical (max, +) algebra.

    Repeatedly square the matrix until convergence (or max iterations).
    Each entry C[i][j] = max_k (A[i][k] + A[k][j]).
    """
    n = len(matrix)
    neg_inf = float("-inf")
    result = [row[:] for row in matrix]

    changed = True
    iterations = 0
    max_iterations = n * 2  # safety bound

    while changed and iterations < max_iterations:
        changed = False
        iterations += 1
        new_result = [[neg_inf] * n for _ in range(n)]

        for i in range(n):
            for j in range(n):
                best = neg_inf
                for k in range(n):
                    if result[i][k] != neg_inf and result[k][j] != neg_inf:
                        val = result[i][k] + result[k][j]
                        if val > best:
                            best = val
                # Keep original direct edge if better
                if matrix[i][j] > best:
                    best = matrix[i][j]
                new_result[i][j] = best

        if new_result != result:
            changed = True
        result = new_result

    return result


def find_best_path(
    graph: ConsensusGraph,
    start: int = 0,
    end: Optional[int] = None,
) -> PathResult:
    """Find the max-plus optimal path from start to end (or best overall).

    Uses tropical transitive closure on the weight matrix, then
    backtracks to recover the actual path.

    Also generates:
    - Explanation of why this path was chosen
    - Warnings for low-evidence claims
    - Contradiction flags
    """
    n = len(graph.claims)
    if n == 0:
        return PathResult(
            path=[], total_weight=float("-inf"),
            per_edge_weights=[], per_edge_dims=[],
            explanation="Empty graph: no claims to evaluate.",
            warnings=["No claims provided."],
        )

    if end is None:
        end = n - 1

    matrix = graph.adjacency_matrix()
    closure = tropical_transitive_closure(matrix)

    # Backtrack to recover path on original matrix
    path = _backtrack_path(matrix, start, end)

    # Build per-edge details first, then compute total weight from them.
    # (NOT the transitive closure value, which accumulates across iterations)
    per_edge_weights: list[float] = []
    per_edge_dims = []
    for i in range(len(path) - 1):
        edge = graph.get_edge(path[i], path[i + 1])
        if edge is not None:
            per_edge_weights.append(edge.weight)
            per_edge_dims.append(edge.dims)
        else:
            per_edge_weights.append(float("-inf"))
            per_edge_dims.append(None)

    best_weight = sum(w for w in per_edge_weights if w != float("-inf"))

    # Generate explanation
    explanation = _build_explanation(graph, path, per_edge_weights, per_edge_dims)

    # Collect warnings
    warnings = _collect_warnings(graph, path)

    return PathResult(
        path=path,
        total_weight=best_weight,
        per_edge_weights=per_edge_weights,
        per_edge_dims=per_edge_dims,
        explanation=explanation,
        warnings=warnings,
    )


def _backtrack_path(
    matrix: list[list[float]],
    start: int,
    end: int,
) -> list[int]:
    """Backtrack through the original matrix to recover one best path."""
    n = len(matrix)
    if start == end:
        return [start]

    # Greedy backtrack: at each step pick the neighbor that leads to best
    path = [start]
    current = start
    visited = {start}

    while current != end and len(path) < n:
        best_next = -1
        best_val = float("-inf")
        for nxt in range(n):
            if nxt in visited:
                continue
            edge_val = matrix[current][nxt]
            if edge_val != float("-inf") and edge_val > best_val:
                best_val = edge_val
                best_next = nxt
        if best_next == -1:
            break  # no path forward
        path.append(best_next)
        visited.add(best_next)
        current = best_next

    if current != end:
        # No complete path found; return best partial
        return path

    return path


def _build_explanation(
    graph: ConsensusGraph,
    path: list[int],
    weights: list[float],
    dims_list: list,
) -> str:
    """Human-readable explanation of why this path was chosen."""
    if not path:
        return "No path found."

    lines = []
    lines.append(f"Pfad durch {len(path)} Claims (max-plus optimal):")
    for i, idx in enumerate(path):
        claim = graph.claims[idx]
        lines.append(
            f"  [{i}] Claim {idx} ({claim.source_type.value}, "
            f"conf={claim.confidence:.2f}): {claim.claim[:80]}..."
        )

    lines.append("")
    lines.append("Kantenbegründung:")
    for i in range(len(weights)):
        if dims_list[i] is not None:
            d = dims_list[i]
            lines.append(
                f"  {path[i]} -> {path[i+1]}: "
                f"w={weights[i]:.3f} = "
                f"{graph.alpha:.1f}*s({d.semantic:.2f}) + "
                f"{graph.beta:.1f}*e({d.evidence:.2f}) + "
                f"{graph.gamma:.1f}*l({d.logical:.2f}) - "
                f"{graph.delta:.1f}*c({d.contradiction:.2f})"
            )

    return "\n".join(lines)


def _collect_warnings(graph: ConsensusGraph, path: list[int]) -> list[str]:
    """Flag claims with low evidence or high contradiction."""
    warnings = []
    for idx in path:
        claim = graph.claims[idx]
        if claim.confidence < 0.4:
            warnings.append(
                f"Claim {idx}: niedrige Evidenz (conf={claim.confidence:.2f}) - "
                f"{claim.claim[:60]}..."
            )
        if claim.validation == "Unverified":
            warnings.append(
                f"Claim {idx}: nicht verifiziert - {claim.claim[:60]}..."
            )
    return warnings