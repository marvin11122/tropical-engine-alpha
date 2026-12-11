#!/usr/bin/env python3
"""
TROPICAL RUNTIME Ω — Autonomous Research Fabric (Section 3)

Multi-source technical research pipeline:

    QUERY
      |
      v
  QUERY EXPANSION
      |
      v
  MULTI-SOURCE SEARCH
      |
      v
  DOCUMENT RETRIEVAL
      |
      v
  CONTENT EXTRACTION
      |
      v
  SOURCE CLASSIFICATION
      |
      v
  CLAIM EXTRACTION
      |
      v
  CROSS-SOURCE COMPARISON
      |
      v
  CONTRADICTION DETECTION
      |
      v
  VERIFIED RESEARCH REPORT

Rules (from Ω spec):
  - Never invent sources.
  - Distinguish measured results from estimates.
  - Distinguish AI opinions from primary evidence.
  - AI-generated answers are identified as AI-generated evidence,
    not independent factual sources.
"""

import json
import re
import sys
import time
import hashlib
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any


# ---------------------------------------------------------------------------
# 3.2 / 3.3 — Research result schema
# ---------------------------------------------------------------------------

class SourceType(str, Enum):
    OFFICIAL_DOCUMENTATION = "OfficialDocumentation"
    SOURCE_CODE = "SourceCode"
    ACADEMIC = "Academic"
    TECHNICAL_ARTICLE = "TechnicalArticle"
    COMMUNITY_DISCUSSION = "CommunityDiscussion"
    AI_GENERATED = "AiGenerated"


class ValidationState(str, Enum):
    UNVERIFIED = "Unverified"
    SUPPORTED = "Supported"
    REPRODUCED = "Reproduced"
    CONTRADICTED = "Contradicted"


@dataclass
class SourceReference:
    url: str
    title: str
    source_type: SourceType
    retrieved_at: str
    confidence: float


@dataclass
class ResearchClaim:
    claim: str
    source_url: str
    source_title: str
    source_type: SourceType
    retrieved_at: str
    confidence: float
    supporting_excerpt: Optional[str] = None
    validation: ValidationState = ValidationState.UNVERIFIED


@dataclass
class ResearchReport:
    query: str
    generated_at: str
    claims: List[ResearchClaim] = field(default_factory=list)
    contradictions: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    sources_consulted: int = 0

    def to_jsonl(self) -> str:
        """Emit one JSONL line per claim, plus a header line."""
        lines = []
        header = {
            "type": "research_report_header",
            "query": self.query,
            "generated_at": self.generated_at,
            "claims_count": len(self.claims),
            "contradictions_count": len(self.contradictions),
            "sources_consulted": self.sources_consulted,
        }
        lines.append(json.dumps(header, ensure_ascii=False))

        for claim in self.claims:
            d = asdict(claim)
            d["type"] = "research_claim"
            lines.append(json.dumps(d, ensure_ascii=False))

        for contradiction in self.contradictions:
            contradiction["type"] = "contradiction"
            lines.append(json.dumps(contradiction, ensure_ascii=False))

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3.1 — Source classification helpers
# ---------------------------------------------------------------------------

def classify_source(url: str, title: str = "", content: str = "") -> SourceType:
    """Classify a source by URL and content heuristics.

    This is a deterministic classifier — no AI guessing. AI-generated
    content must be explicitly flagged by the caller.
    """
    url_l = url.lower()
    title_l = title.lower()
    content_l = content.lower()

    # Official documentation
    official_domains = [
        "nvidia.com", "developer.nvidia.com", "docs.nvidia.com",
        "cuda.readthedocs.io", "llvm.org", "gcc.gnu.org",
        "iso.org", "ieee.org", "acm.org",
        "python.org", "rust-lang.org",
        "linux-kernel.org", "kernel.org",
    ]
    if any(d in url_l for d in official_domains):
        return SourceType.OFFICIAL_DOCUMENTATION

    # Source code repositories
    code_domains = ["github.com", "gitlab.com", "bitbucket.org", "sourceware.org"]
    if any(d in url_l for d in code_domains):
        return SourceType.SOURCE_CODE

    # Academic
    academic_domains = ["arxiv.org", "ieee.org", "acm.org", "springer.com",
                        "sciencedirect.com", "researchgate.net"]
    if any(d in url_l for d in academic_domains):
        return SourceType.ACADEMIC

    # Community discussion
    community_domains = ["stackoverflow.com", "reddit.com", "news.ycombinator.com",
                         "quora.com", "stackexchange.com"]
    if any(d in url_l for d in community_domains):
        return SourceType.COMMUNITY_DISCUSSION

    # Heuristic: technical article
    if any(k in url_l for k in ["blog", "article", "tech", "engineering"]):
        return SourceType.TECHNICAL_ARTICLE

    return SourceType.TECHNICAL_ARTICLE


def is_ai_generated(marker: str) -> bool:
    """Check if content explicitly marks itself as AI-generated."""
    ai_markers = [
        "generated by", "ai-generated", "language model",
        "openai", "anthropic", "gemini", "llama", "gpt-",
        "this response was generated",
    ]
    m = marker.lower()
    return any(x in m for x in ai_markers)


# ---------------------------------------------------------------------------
# 3.4 — Claim extraction (heuristic, deterministic)
# ---------------------------------------------------------------------------

def extract_claims_from_text(
    text: str,
    source_url: str,
    source_title: str,
    source_type: SourceType,
    retrieved_at: str,
    ai_generated: bool = False,
) -> List[ResearchClaim]:
    """Extract factual claims from retrieved text using heuristics.

    We look for sentences containing technical assertions:
    - measurements with units (ms, GB/s, °C, etc.)
    - comparative language (faster, slower, improves, etc.)
    - definitional statements (is, provides, enables, allows, etc.)
    - platform or capability claims
    """
    claims = []
    if not text:
        return claims

    # Split into sentences (naive but deterministic)
    sentences = re.split(r'(?<=[.!?])\s+', text)

    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 15:
            continue

        # Heuristic 1: measurement with unit
        has_measurement = bool(re.search(
            r'\d+(\.\d+)?\s*(ms|µs|ns|GB/s|MB/s|GB|MB|GHz|MHz|°C|%|×|x|GFLOPS|TFLOPS)',
            sentence
        ))

        # Heuristic 2: comparative performance claim
        has_comparison = bool(re.search(
            r'(faster|slower|better|worse|higher|lower|improves|reduces|increases|decreases|'
            r'accelerat|optimiz|boost|enhances)',
            sentence, re.IGNORECASE
        ))

        # Heuristic 3: definitional / capability statement
        has_definition = bool(re.search(
            r'\b(is|are|provides|enables|allows|supports|includes|consists of|'
            r'represents|defines|offers|delivers)\b',
            sentence, re.IGNORECASE
        )) and bool(re.search(
            r'\b(CUDA|GPU|CPU|parallel|accelerat|compute|platform|'
            r'kernel|memory|bandwidth|throughput|latency)\b',
            sentence, re.IGNORECASE
        ))

        if has_measurement or has_comparison or has_definition:
            # Base confidence depends on source type
            if source_type == SourceType.OFFICIAL_DOCUMENTATION:
                confidence = 0.85
            elif source_type == SourceType.ACADEMIC:
                confidence = 0.8
            elif source_type == SourceType.SOURCE_CODE:
                confidence = 0.75
            elif source_type == SourceType.TECHNICAL_ARTICLE:
                confidence = 0.6
            elif source_type == SourceType.COMMUNITY_DISCUSSION:
                confidence = 0.45
            else:
                confidence = 0.5

            if ai_generated:
                confidence = min(confidence, 0.35)  # AI opinions capped low

            claims.append(ResearchClaim(
                claim=sentence,
                source_url=source_url,
                source_title=source_title,
                source_type=SourceType.AI_GENERATED if ai_generated else source_type,
                retrieved_at=retrieved_at,
                confidence=confidence,
                supporting_excerpt=sentence[:250],
                validation=ValidationState.UNVERIFIED,
            ))

    return claims


# ---------------------------------------------------------------------------
# 3.4 — Cross-source comparison & contradiction detection
# ---------------------------------------------------------------------------

def compare_claims(claims: List[ResearchClaim]) -> List[Dict[str, Any]]:
    """Detect contradictions between claims from different sources.

    Very simple heuristic: if two claims from different sources contain
    conflicting numbers for the same unit (e.g. "5 GB/s" vs "16 GB/s"),
    flag as potential contradiction.
    """
    contradictions = []

    # Group by unit type
    unit_groups: Dict[str, List[ResearchClaim]] = {}
    for claim in claims:
        # Extract unit mentions
        units = re.findall(r'(\d+(?:\.\d+)?)\s*(GB/s|MB/s|GB|MB|ms|µs|ns|°C|%)', claim.claim)
        for value, unit in units:
            unit_groups.setdefault(unit, []).append((claim, float(value)))

    for unit, entries in unit_groups.items():
        if len(entries) < 2:
            continue
        # Check for wide spread (> 3x difference)
        values = [v for _, v in entries]
        if max(values) / min(values) > 3.0 if min(values) > 0 else False:
            c1, c2 = entries[0], entries[1]
            contradictions.append({
                "type": "contradiction",
                "unit": unit,
                "claim_1": c1[0].claim,
                "source_1": c1[0].source_url,
                "value_1": c1[1],
                "claim_2": c2[0].claim,
                "source_2": c2[0].source_url,
                "value_2": c2[1],
                "severity": "high" if max(values) / min(values) > 5.0 else "medium",
            })

    return contradictions


# ---------------------------------------------------------------------------
# 3.4 — Report generation
# ---------------------------------------------------------------------------

def generate_report(
    query: str,
    claims: List[ResearchClaim],
    contradictions: List[Dict[str, Any]],
    sources_consulted: int,
) -> ResearchReport:
    return ResearchReport(
        query=query,
        generated_at=datetime.now(timezone.utc).isoformat(),
        claims=claims,
        contradictions=contradictions,
        summary=(
            f"Researched '{query}' across {sources_consulted} sources. "
            f"Extracted {len(claims)} claims. "
            f"Detected {len(contradictions)} potential contradictions."
        ),
        sources_consulted=sources_consulted,
    )


# ---------------------------------------------------------------------------
# 3.4 — JSONL output
# ---------------------------------------------------------------------------

def write_jsonl(report: ResearchReport, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(report.to_jsonl() + "\n")


# ---------------------------------------------------------------------------
# CLI entry point (stub for manual orchestration)
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: research_fabric.py <query> [output.jsonl]")
        sys.exit(1)

    query = sys.argv[1]
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("research_report.jsonl")

    # This CLI is a framework stub. The actual search/fetch steps are
    # orchestrated by the Cognitive Orchestrator (Ω Section 2) using
    # web search and HTTP fetch tools. See research_fabric_orchestrator.py
    # for the wired version.
    print(f"Research Fabric CLI — query: {query}")
    print(f"Output will be written to: {output}")
    print("")
    print("Note: Use the orchestrated pipeline (websearch + webfetch + this module)")
    print("to populate claims, then call write_jsonl() to emit the report.")


if __name__ == "__main__":
    main()