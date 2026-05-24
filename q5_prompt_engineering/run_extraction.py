from __future__ import annotations

import asyncio
import re
from pathlib import Path

from huggingface_hub import AsyncInferenceClient

from config import settings
from logger import get_logger

log = get_logger(__name__)


def load_prompts() -> tuple[str, str]:
    text = (Path(__file__).parent / "prompts.md").read_text()
    sections = re.split(r"^## ", text, flags=re.M)
    by_title = {}
    for s in sections[1:]:
        title, _, body = s.partition("\n")
        by_title[title.strip()] = body.strip()
    return by_title["System prompt"], by_title["User prompt template"]


class TranscriptExtractor:
    async def extract(self, transcript: str) -> str:
        system, template = load_prompts()
        user = template.replace("{transcript}", transcript)
        async with AsyncInferenceClient(
            provider="auto",
            api_key=settings.hf_token.get_secret_value(),
            timeout=settings.hf_timeout_seconds,
        ) as client:
            result = await client.chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                model=settings.llm_model,
                max_tokens=settings.hf_max_tokens,
            )
        for line in result.choices[0].message.content.splitlines():
            cleaned = line.strip().strip("`")
            if cleaned:
                return cleaned
        return "MISSING,MISSING,MISSING,MISSING,MISSING"


async def main() -> None:
    paths = sorted((Path(__file__).parent / "examples").glob("*.txt"))
    if not paths:
        log.warning("no .txt files found")
        return
    extractor = TranscriptExtractor()
    lines = await asyncio.gather(*(extractor.extract(p.read_text()) for p in paths))
    for path, line in zip(paths, lines):
        log.info(f"processed {path.name}")
        print(line)


if __name__ == "__main__":
    asyncio.run(main())
