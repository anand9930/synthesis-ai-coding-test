from __future__ import annotations

from q4_rag_pipeline.vector_store import SearchResult


def format_param_list(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + f", and {names[-1]}"


class MockLLM:
    async def generate(self, query: str, chunks: list[SearchResult]) -> str:
        if not chunks:
            return "No matching endpoints found."
        m = chunks[0].metadata
        action = m.get("summary", "use this endpoint").rstrip(".").lower()
        method = m["method"]
        path = m["path"]
        params = format_param_list(m.get("param_names", []))
        first = f"To {action}, call {method} {path}"
        if params:
            first += f" with {params}"
        sentences = [first + "."]
        rate = m.get("rate_limit_rpm")
        if rate is not None:
            sentences.append(f"Tenant rate limit is {rate} rpm.")
        base = m.get("base_url")
        if base:
            sentences.append(f"Base URL is {base}.")
        return " ".join(sentences)
