from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send concurrent requests to FastAPI so Triton can batch them dynamically."
    )
    parser.add_argument("--base-url", default="http://localhost:8008")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--vector-length", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=10.0)
    return parser.parse_args()


async def send_request(
    client: httpx.AsyncClient,
    request_index: int,
    vector_length: int,
) -> dict[str, object]:
    payload = {"values": [float(request_index + offset + 1) for offset in range(vector_length)]}

    started_at = time.perf_counter()
    response = await client.post("/predict", json=payload)
    duration_ms = round((time.perf_counter() - started_at) * 1000, 2)

    body: dict[str, object]
    try:
        body = response.json()
    except json.JSONDecodeError:
        body = {"raw": response.text}

    return {
        "request_index": request_index,
        "status_code": response.status_code,
        "duration_ms": duration_ms,
        "body": body,
    }


async def main() -> None:
    args = parse_args()

    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.timeout) as client:
        started_at = time.perf_counter()
        results = await asyncio.gather(
            *(send_request(client, index, args.vector_length) for index in range(args.requests))
        )
        total_duration = round(time.perf_counter() - started_at, 3)

    status_summary = Counter(result["status_code"] for result in results)
    output = {
        "base_url": args.base_url,
        "request_count": args.requests,
        "vector_length": args.vector_length,
        "elapsed_seconds": total_duration,
        "status_summary": dict(status_summary),
        "sample_results": results[: min(3, len(results))],
        "next_step": "Check Triton logs for request_count > 1 to confirm dynamic batching.",
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
