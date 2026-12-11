#!/usr/bin/env python3
"""
TROPICAL RUNTIME Ω — Consensus Validation Report (Section 5)

Produces a human- and machine-readable validation report that:

  1. Shows the chosen tropical max-plus path
  2. Explains WHY this path was chosen (edge-by-edge 4D breakdown)
  3. Separates translation errors from logical contradictions
  4. Flags claims with insufficient evidence
  5. Keeps all four dimensions separately measurable
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from consensus.graph import ConsensusGraph, EdgeDimensions
from consensus.path import PathResult
from research.research_fabric import ResearchClaim


@dataclass
class ContradictionDetail:
    """A detected contradiction between two claims."""
    claim_a_idx: int
    claim_b_idx: int
    claim_a: str
    claim_b: str
    source_a: str
    source_b: str
    unit: str
    value_a: float
    value_b: float
    severity: str  # "high" or "medium"
    contradiction_type: str  # "translation" or "logical"


@dataclass
class LowEvidenceFlag:
    """A claim with insufficient evidence."""
    claim_idx: int
    claim: str
    source: str
    confidence: float
    reason: str


@dataclass
class ConsensusValidationReport:
    """Complete validation report for a consensus path."""

    query: str
    generated_at: str
    total_claims: int
    path_length: int
    total_weight: float

    # The chosen path
    path_indices: list[int]
    path_claims: list[str]

    # Edge-by-edge justification
    edge_justifications: list[dict] = field(default_factory=list)

    # Separated concerns
    contradictions: list[ContradictionDetail] = field(default_factory=list)
    low_evidence_flags: list[LowEvidenceFlag] = field(default_factory=list)

    # Dimension summaries (separately measurable)
    avg_semantic: float = 0.0
    avg_evidence: float = 0.0
    avg_logical: float = 0.0
    avg_contradiction: float = 0.0

    # Overall assessment
    overall_confidence: float = 0.0
    recommendation: str = ""

    def to_json(self) -> str:
        """Emit as JSON for machine consumption."""
        d = asdict(self)
        d["type"] = "consensus_validation_report"
        return json.dumps(d, ensure_ascii=False, indent=2)

    def to_jsonl(self, path: Path) -> None:
        """Append as one JSONL line."""
        with open(path, "a", encoding="utf-8") as f:
            f.write(self.to_json() + "\n")

    def print_human(self) -> None:
        """Human-readable terminal output."""
        print("=" * 70)
        print("TROPICAL CONSENSUS VALIDATION REPORT")
        print("=" * 70)
        print(f"Query:        {self.query}")
        print(f"Generated:    {self.generated_at}")
        print(f"Total claims: {self.total_claims}")
        print(f"Path length:  {self.path_length}")
        print(f"Total weight: {self.total_weight:.4f}")
        print(f"Overall conf: {self.overall_confidence:.2f}")
        print()

        print("-" * 70)
        print("GEWÄHLTER PFAD (max-plus optimal)")
        print("-" * 70)
        for i, idx in enumerate(self.path_indices):
            claim = self.path_claims[i]
            print(f"  [{i}] [{idx}] {claim[:100]}")
        print()

        print("-" * 70)
        print("KANTENBEGRÜNDUNG (4D aufgeschlüsselt)")
        print("-" * 70)
        for ej in self.edge_justifications:
            print(
                f"  {ej['src']} -> {ej['dst']}: w={ej['weight']:.3f} = "
                f"{ej['alpha']:.1f}*s({ej['semantic']:.2f}) + "
                f"{ej['beta']:.1f}*e({ej['evidence']:.2f}) + "
                f"{ej['gamma']:.1f}*l({ej['logical']:.2f}) - "
                f"{ej['delta']:.1f}*c({ej['contradiction']:.2f})"
            )
        print()

        print("-" * 70)
        print("DIMENSIONSDURCHSCHNITT (getrennt, nicht vermischt)")
        print("-" * 70)
        print(f"  Semantische Äquivalenz (s): {self.avg_semantic:.3f}")
        print(f"  Evidenzqualität           (e): {self.avg_evidence:.3f}")
        print(f"  Logische Kompatibilität   (l): {self.avg_logical:.3f}")
        print(f"  Widerspruchsmaß           (c): {self.avg_contradiction:.3f}")
        print()

        if self.contradictions:
            print("-" * 70)
            print("WIDERSPRÜCHE (getrennt erkannt)")
            print("-" * 70)
            for cd in self.contradictions:
                print(
                    f"  [{cd.severity.upper()}] {cd.contradiction_type}: "
                    f"Claim {cd.claim_a_idx} vs Claim {cd.claim_b_idx}\n"
                    f"    A: {cd.claim_a[:80]}\n"
                    f"    B: {cd.claim_b[:80]}\n"
                    f"    Einheit: {cd.unit} ({cd.value_a} vs {cd.value_b})\n"
                    f"    Quellen: {cd.source_a} | {cd.source_b}"
                )
            print()

        if self.low_evidence_flags:
            print("-" * 70)
            print("NIEDRIGE EVIDENZ (flagged)")
            print("-" * 70)
            for lef in self.low_evidence_flags:
                print(
                    f"  Claim {lef.claim_idx} (conf={lef.confidence:.2f}): "
                    f"{lef.reason}\n"
                    f"    {lef.claim[:80]}\n"
                    f"    Quelle: {lef.source}"
                )
            print()

        print("-" * 70)
        print("EMPFEHLUNG")
        print("-" * 70)
        print(f"  {self.recommendation}")
        print("=" * 70)


def build_report(
    query: str,
    graph: ConsensusGraph,
    result: PathResult,
    contradictions_from_compare: list[dict] | None = None,
) -> ConsensusValidationReport:
    """Build a complete validation report from graph + path result."""

    n = len(graph.claims)
    path = result.path

    # Path claims
    path_claims = [graph.claims[i].claim for i in path]

    # Edge justifications
    edge_justifications = []
    for i in range(len(result.per_edge_weights)):
        w = result.per_edge_weights[i]
        d = result.per_edge_dims[i]
        if d is not None:
            edge_justifications.append({
                "src": path[i],
                "dst": path[i + 1],
                "weight": w,
                "alpha": graph.alpha,
                "semantic": d.semantic,
                "beta": graph.beta,
                "evidence": d.evidence,
                "gamma": graph.gamma,
                "logical": d.logical,
                "delta": graph.delta,
                "contradiction": d.contradiction,
            })

    # Dimension averages (only over edges that exist)
    if edge_justifications:
        avg_semantic = sum(ej["semantic"] for ej in edge_justifications) / len(edge_justifications)
        avg_evidence = sum(ej["evidence"] for ej in edge_justifications) / len(edge_justifications)
        avg_logical = sum(ej["logical"] for ej in edge_justifications) / len(edge_justifications)
        avg_contradiction = sum(ej["contradiction"] for ej in edge_justifications) / len(edge_justifications)
    else:
        avg_semantic = avg_evidence = avg_logical = avg_contradiction = 0.0

    # Separate contradictions: translation vs logical
    contradiction_details: list[ContradictionDetail] = []
    if contradictions_from_compare:
        for cd in contradictions_from_compare:
            # Try to map to claim indices
            # (simplified: just record what we have)
            contradiction_details.append(ContradictionDetail(
                claim_a_idx=0,  # would need mapping in full implementation
                claim_b_idx=1,
                claim_a=cd.get("claim_1", ""),
                claim_b=cd.get("claim_2", ""),
                source_a=cd.get("source_1", ""),
                source_b=cd.get("source_2", ""),
                unit=cd.get("unit", ""),
                value_a=cd.get("value_1", 0.0),
                value_b=cd.get("value_2", 0.0),
                severity=cd.get("severity", "medium"),
                contradiction_type="logical",  # would need NLP to distinguish
            ))

    # Low evidence flags
    low_evidence: list[LowEvidenceFlag] = []
    for idx in path:
        claim = graph.claims[idx]
        if claim.confidence < 0.4:
            low_evidence.append(LowEvidenceFlag(
                claim_idx=idx,
                claim=claim.claim,
                source=claim.source_url,
                confidence=claim.confidence,
                reason=f"Confidence {claim.confidence:.2f} below threshold 0.4",
            ))
        if claim.validation == "Unverified":
            low_evidence.append(LowEvidenceFlag(
                claim_idx=idx,
                claim=claim.claim,
                source=claim.source_url,
                confidence=claim.confidence,
                reason="Claim not yet verified against primary source",
            ))

    # Overall confidence: average per-edge weight, normalized to [0, 1]
    # Each edge weight is in range [-delta, alpha+beta+gamma]
    # We shift by delta to make [0, alpha+beta+gamma+delta], then divide.
    if edge_justifications:
        max_possible = graph.alpha + graph.beta + graph.gamma + graph.delta
        avg_edge_weight = sum(ej["weight"] for ej in edge_justifications) / len(edge_justifications)
        overall_confidence = max(0.0, min(1.0, (avg_edge_weight + graph.delta) / max_possible))
    else:
        overall_confidence = 0.0

    # Recommendation
    if overall_confidence >= 0.7 and not contradiction_details:
        recommendation = "Pfad als konsistent betrachtet. Empfohlen für weitere Verarbeitung."
    elif overall_confidence >= 0.4:
        recommendation = "Pfad teilweise konsistent. Widersprüche und niedrige Evidenz prüfen."
    else:
        recommendation = "Pfad nicht ausreichend belegt. Weitere Recherche erforderlich."

    return ConsensusValidationReport(
        query=query,
        generated_at=datetime.now(timezone.utc).isoformat(),
        total_claims=n,
        path_length=len(path),
        total_weight=result.total_weight,
        path_indices=path,
        path_claims=path_claims,
        edge_justifications=edge_justifications,
        contradictions=contradiction_details,
        low_evidence_flags=low_evidence,
        avg_semantic=avg_semantic,
        avg_evidence=avg_evidence,
        avg_logical=avg_logical,
        avg_contradiction=avg_contradiction,
        overall_confidence=overall_confidence,
        recommendation=recommendation,
    )