from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from huggingface_hub import AsyncInferenceClient
from sentence_transformers import SentenceTransformer

from config import settings
from logger import get_logger
from q4_rag_pipeline.document_loader import build_chunks, load_metadata, load_openapi
from q4_rag_pipeline.mock_llm import MockLLM
from q4_rag_pipeline.vector_store import SearchResult, VectorStore

log = get_logger(__name__)

SAMPLE_DIR = Path(__file__).parent / settings.sample_docs_dir
SYSTEM_PROMPT = (
    "You are an API support assistant. Answer the user's question concisely using "
    "ONLY the provided endpoint context. Cite endpoint paths and parameter names. "
    "If the context includes a rate limit or base URL, include it."
)


class HFLLM:
    def __init__(self, model: str = settings.llm_model) -> None:
        self.model = model

    async def generate(self, query: str, chunks: list[SearchResult]) -> str:
        context = "\n\n".join(c.metadata.get("text", "") for c in chunks)
        user = (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\nAnswer in 1-3 sentences."
        )
        async with AsyncInferenceClient(
            provider="auto",
            api_key=settings.hf_token.get_secret_value(),
            timeout=settings.hf_timeout_seconds,
        ) as client:
            result = await client.chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
                model=self.model,
                max_tokens=settings.hf_max_tokens,
            )
        return result.choices[0].message.content.strip()


class RAGPipeline:
    def __init__(self, llm) -> None:
        self.llm = llm
        self.store = None
        self.embed_model_cache = None

    @property
    def embed_model(self) -> SentenceTransformer:
        if self.embed_model_cache is None:
            log.info(f"loading embedding model {settings.hf_embed_model}")
            self.embed_model_cache = SentenceTransformer(
                settings.hf_embed_model,
                token=settings.hf_token.get_secret_value(),
            )
        return self.embed_model_cache

    def embed(self, text: str) -> np.ndarray:
        return np.asarray(self.embed_model.encode(text), dtype=np.float32)

    def index(self, chunks: list[dict]) -> None:
        if settings.index_path.exists():
            self.store = VectorStore.load(settings.index_path)
            log.info(f"loaded existing index from {settings.index_path}")
            return
        log.info(f"embedding {len(chunks)} chunks")
        texts = [c["text"] for c in chunks]
        vectors = np.asarray(self.embed_model.encode(texts), dtype=np.float32)
        self.store = VectorStore(dim=int(vectors.shape[1]))
        for chunk, vec in zip(chunks, vectors):
            meta = {**chunk["metadata"], "text": chunk["text"]}
            self.store.add(chunk["id"], vec, meta)
        settings.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.store.save(settings.index_path)
        log.info(f"saved index to {settings.index_path}")

    async def query(self, q: str, k: int = settings.top_k) -> tuple[str, list[SearchResult]]:
        if self.store is None:
            log.warning("query() called before index() -- returning empty result")
            return ("", [])
        qv = self.embed(q)
        hits = self.store.search(qv, k=k)
        answer = await self.llm.generate(q, hits)
        return answer, hits


async def main() -> None:
    endpoints = load_openapi(SAMPLE_DIR / settings.openapi_filename)
    metadata = load_metadata(SAMPLE_DIR / settings.metadata_filename)
    chunks = build_chunks(endpoints, metadata)
    log.info(f"built {len(chunks)} chunks")

    llm = HFLLM() if settings.q4_use_real_llm else MockLLM()
    log.info(f"using {type(llm).__name__}")
    pipeline = RAGPipeline(llm=llm)
    pipeline.index(chunks)

    query = "How do I create a billing record, and what is the rate limit?"
    answer, hits = await pipeline.query(query)
    log.info(f"query: {query}")
    log.info(f"retrieved: {[h.id for h in hits]}")
    log.info(f"answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
