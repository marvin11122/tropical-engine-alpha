#!/usr/bin/env python3
"""
TROPICAL RUNTIME Ω — Research Fabric Orchestrator

Wires the research_fabric pipeline to live web search and HTTP fetch.
This is the Cognitive Orchestrator's research arm (Ω Section 2 + Section 3).

Usage:
    python research/research_orchestrator.py "max-plus matrix multiplication CUDA optimization"

The orchestrator:
  1. Expands the query into multiple search variants.
  2. Searches the web for each variant.
  3. Fetches the top results.
  4. Classifies sources (official docs, source code, academic, etc.).
  5. Extracts factual claims with provenance.
  6. Detects cross-source contradictions.
  7. Emits a verified research report as JSONL.
"""

import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

# Import the research fabric pipeline
sys.path.insert(0, str(Path(__file__).parent))
from research_fabric import (
    SourceType, ResearchClaim, ResearchReport,
    classify_source, is_ai_generated,
    extract_claims_from_text, compare_claims,
    generate_report, write_jsonl,
)


def expand_query(query: str) -> list[str]:
    """Section 3.4 — Query expansion: multiple search variants."""
    variants = [
        query,
        f"{query} implementation",
        f"{query} benchmark performance",
        f"{query} source code github",
    ]
    return variants


def search_web(query: str, limit: int = 5) -> list[dict]:
    """
    Section 3.4 — Multi-source search.
    
    NOTE: This function is a placeholder for the actual web search tool
    integration. In the Ω architecture, the Cognitive Orchestrator calls
    the web search tool and passes results here. For demonstration, we
    return an empty list and expect the caller to inject results.
    
    To wire live search, replace this with calls to the websearch tool.
    """
    return []


def fetch_document(url: str) -> dict:
    """
    Section 3.4 — Document retrieval.
    
    NOTE: Placeholder for HTTP fetch tool integration. The orchestrator
    calls webfetch and passes the result here.
    """
    return {
        "url": url,
        "title": "",
        "content": "",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def run_research(query: str, output_path: Path) -> ResearchReport:
    """Execute the full research pipeline."""
    print(f"[Research Fabric] Query: {query}")
    print(f"[Research Fabric] Started: {datetime.now(timezone.utc).isoformat()}\n")

    # 1. Query expansion
    variants = expand_query(query)
    print(f"[Research Fabric] Search variants: {len(variants)}")
    for v in variants:
        print(f"  - {v}")

    # 2-6. Search, fetch, classify, extract, compare
    all_claims: list[ResearchClaim] = []
    sources_consulted = 0

    for variant in variants:
        print(f"\n[Research Fabric] Searching: {variant}")
        results = search_web(variant)
        
        for result in results[:3]:  # Top 3 per variant
            url = result.get("url", "")
            title = result.get("title", "")
            print(f"  Fetching: {url}")
            
            doc = fetch_document(url)
            content = doc.get("content", "")
            
            # Classify source
            source_type = classify_source(url, title, content)
            
            # Check if AI-generated
            ai_gen = is_ai_generated(content)
            
            # Extract claims
            retrieved_at = doc.get("fetched_at", datetime.now(timezone.utc).isoformat())
            claims = extract_claims_from_text(
                content, url, title, source_type, retrieved_at, ai_generated
            )
            
            all_claims.extend(claims)
            sources_consulted += 1
            print(f"    Source type: {source_type.value}, Claims: {len(claims)}")

    # 7. Cross-source comparison & contradiction detection
    contradictions = compare_claims(all_claims)
    print(f"\n[Research Fabric] Contradictions detected: {len(contradictions)}")

    # 8. Generate report
    report = generate_report(query, all_claims, contradictions, sources_consulted)
    
    # 9. Write JSONL
    write_jsonl(report, output_path)
    print(f"\n[Research Fabric] Report written to: {output_path}")
    print(f"[Research Fabric] Claims: {len(all_claims)}, Sources: {sources_consulted}")
    
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: research_orchestrator.py <query> [output.jsonl]")
        sys.exit(1)

    query = sys.argv[1]
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("research_report.jsonl")

    report = run_research(query, output)
    print(report.summary)