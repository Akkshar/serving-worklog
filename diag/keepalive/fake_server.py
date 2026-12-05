#!/usr/bin/env python3
"""Stand-in for the stacks' OpenAI /v1/completions streaming endpoint, for the v1.1 keep-alive tests. No GPU.
Served by uvicorn (the version both venvs pin) with timeout_keep_alive = 5 s, as vLLM and SGLang set it.
Streams max_tokens one-character chunks, then a usage chunk and [DONE], the same SSE shape client.py parses.
Records each request's client port, so the tests can tell a reused connection from a new one (GET /ports drains it).
"""
import argparse
import asyncio
import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
PORTS = []
CHUNK_DELAY = 0.0


@app.post("/v1/completions")
async def completions(req: Request):
    body = await req.json()
    PORTS.append(req.client.port)
    n_in, n_out = len(body["prompt"]), int(body["max_tokens"])

    async def gen():
        for _ in range(n_out):
            yield "data: " + json.dumps({"choices": [{"index": 0, "text": "x"}]}) + "\n\n"
            await asyncio.sleep(CHUNK_DELAY)
        usage = {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}
        yield "data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/ports")
async def ports():
    p = list(PORTS)
    PORTS.clear()
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--keepalive", type=float, default=5.0)
    ap.add_argument("--chunk-delay", type=float, default=0.002)
    a = ap.parse_args()
    CHUNK_DELAY = a.chunk_delay
    uvicorn.run(app, host="127.0.0.1", port=a.port, timeout_keep_alive=a.keepalive, log_level="warning")
