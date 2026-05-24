from __future__ import annotations

import json
from pathlib import Path


def load_openapi(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    records = []
    for route, methods in data.get("paths", {}).items():
        for method, op in methods.items():
            records.append(
                {
                    "method": method.upper(),
                    "path": route,
                    "summary": op.get("summary", ""),
                    "parameters": op.get("parameters", []),
                    "responses": sorted(op.get("responses", {}).keys()),
                    "security": op.get("security", []),
                }
            )
    return records


def load_metadata(path: Path) -> dict[str, dict]:
    return json.loads(Path(path).read_text())


def format_params(params: list[dict]) -> str:
    if not params:
        return "none"
    parts = []
    for p in params:
        name = p.get("name", "?")
        required = "required" if p.get("required") else "optional"
        schema = p.get("schema", {})
        type_ = schema.get("type", "?")
        parts.append(f"{name} ({type_}, {required})")
    return ", ".join(parts)


def build_chunks(endpoints: list[dict], metadata: dict[str, dict]) -> list[dict]:
    chunks = []
    for ep in endpoints:
        path = ep["path"]
        meta = metadata.get(path, {})
        auth = "Bearer token" if ep["security"] else "none"
        required_params = [p["name"] for p in ep["parameters"] if p.get("required")]
        text = (
            f"Endpoint: {ep['method']} {path}\n"
            f"Summary: {ep['summary']}\n"
            f"Parameters: {format_params(ep['parameters'])}\n"
            f"Auth: {auth}\n"
            f"Responses: {', '.join(ep['responses']) or 'n/a'}\n"
            f"Rate limit: {meta.get('rate_limit_rpm', 'n/a')} rpm\n"
            f"Base URL: {meta.get('base_url', 'n/a')}\n"
            f"Tenant: {meta.get('tenant', 'n/a')}"
        )
        chunks.append(
            {
                "id": f"{ep['method']}_{path}",
                "text": text,
                "metadata": {
                    "method": ep["method"],
                    "path": path,
                    "summary": ep["summary"],
                    "param_names": required_params,
                    "rate_limit_rpm": meta.get("rate_limit_rpm"),
                    "base_url": meta.get("base_url"),
                    "tenant": meta.get("tenant"),
                },
            }
        )
    return chunks
