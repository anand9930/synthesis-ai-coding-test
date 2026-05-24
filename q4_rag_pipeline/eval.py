from __future__ import annotations

import asyncio
from pathlib import Path

from config import settings
from logger import get_logger
from q4_rag_pipeline.document_loader import build_chunks, load_metadata, load_openapi
from q4_rag_pipeline.mock_llm import MockLLM
from q4_rag_pipeline.rag_pipeline import HFLLM, RAGPipeline

log = get_logger(__name__)

SAMPLE_DIR = Path(__file__).parent / settings.sample_docs_dir

# (query, category, manual_judgment)
QUERIES = [
    ("How do I list customers?", "spec-only", "correct"),
    ("What is the rate limit for the billing endpoint?", "metadata-only", "correct"),
    (
        "How do I create a billing record, and what is the rate limit?",
        "joined",
        "partial",
    ),
]


async def main() -> None:
    endpoints = load_openapi(SAMPLE_DIR / settings.openapi_filename)
    metadata = load_metadata(SAMPLE_DIR / settings.metadata_filename)
    chunks = build_chunks(endpoints, metadata)

    llm = HFLLM() if settings.q4_use_real_llm else MockLLM()
    log.info(f"using {type(llm).__name__}")
    pipeline = RAGPipeline(llm=llm)
    pipeline.index(chunks)

    for q, category, judgment in QUERIES:
        answer, hits = await pipeline.query(q)
        log.info("=" * 60)
        log.info(f"query ({category}): {q}")
        log.info("retrieved chunks:")
        for h in hits:
            log.info(f"  - {h.id} (score={h.score:.3f})")
        log.info(f"answer: {answer}")
        log.info(f"manual judgment: {judgment}")


if __name__ == "__main__":
    asyncio.run(main())
