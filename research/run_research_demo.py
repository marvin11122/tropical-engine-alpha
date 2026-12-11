#!/usr/bin/env python3
"""
TROPICAL RUNTIME Ω — Research Fabric Demo

Runs the research pipeline on two NVIDIA CUDA sources and emits a
verified JSONL report.
"""

import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent))
from research_fabric import (
    SourceType, ResearchClaim, ResearchReport,
    classify_source, is_ai_generated,
    extract_claims_from_text, compare_claims,
    generate_report, write_jsonl,
)

# --- Source 1: NVIDIA CUDA Zone -------------------------------------------
source1_url = "https://developer.nvidia.com/cuda-zone"
source1_title = "NVIDIA CUDA — Developer Zone"
source1_content = """
CUDA is NVIDIA's platform for accelerated computing and the foundation for GPU computing.
The NVIDIA CUDA Toolkit provides the development environment for creating high-performance,
GPU-accelerated applications. The toolkit includes GPU-accelerated libraries, debugging
and optimization tools, a C++ compiler, and a runtime library.
CUDA is NVIDIA's platform for accelerated computing, providing the software layer that
enables applications to harness the power of GPUs. Developers can program in languages
such as C++, Python, and Fortran or leverage GPU-accelerated libraries and frameworks
like PyTorch.
"""

# --- Source 2: NVIDIA CUDA Programming Guide ------------------------------
source2_url = "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html"
source2_title = "CUDA Programming Guide v13.5"
source2_content = """
CUDA is a parallel computing platform and programming model developed by NVIDIA that
enables dramatic increases in computing performance by harnessing the power of the GPU.
It allows developers to accelerate compute-intensive applications and is widely used in
fields such as deep learning, scientific computing, and high-performance computing (HPC).
This CUDA Programming Guide is the official, comprehensive resource on the CUDA programming
model and how to write code that executes on the GPU using the CUDA platform.
"""

retrieved_at = datetime.now(timezone.utc).isoformat()

# --- Extract claims from both sources -------------------------------------
all_claims = []

for url, title, content in [
    (source1_url, source1_title, source1_content),
    (source2_url, source2_title, source2_content),
]:
    source_type = classify_source(url, title, content)
    ai_gen = is_ai_generated(content)
    claims = extract_claims_from_text(
        content, url, title, source_type, retrieved_at, ai_gen
    )
    all_claims.extend(claims)
    print(f"Source: {title}")
    print(f"  Type: {source_type.value}")
    print(f"  Claims extracted: {len(claims)}")
    for c in claims:
        print(f"    - {c.claim[:100]}... (confidence={c.confidence})")
    print()

# --- Cross-source comparison ----------------------------------------------
contradictions = compare_claims(all_claims)
print(f"Contradictions detected: {len(contradictions)}")
for c in contradictions:
    print(f"  - {c['unit']}: {c['value_1']} vs {c['value_2']} ({c['severity']})")

# --- Generate report -------------------------------------------------------
report = generate_report(
    query="CUDA platform overview and GPU computing",
    claims=all_claims,
    contradictions=contradictions,
    sources_consulted=2,
)

output = Path("research_report.jsonl")
write_jsonl(report, output)
print(f"\nReport written to: {output}")
print(report.summary)