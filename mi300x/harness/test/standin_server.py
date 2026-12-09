#!/usr/bin/env python3
"""CPU test only: a stand-in for vLLM's or SGLang's OpenAI server inside the fake container, built on
diag/keepalive/fake_server.py (the v1.1 keep-alive tests). No GPU, no model.
- Waits --load-s before listening (model load), printing log lines as the stack would.
- Prints the stack's KV capacity lines, the ones kv_rule.py parses (bootstrap.sh's KV probe, run.json's kv_logged):
  vLLM's pool, tokens and concurrency; SGLang's token pool, state pool (hybrid models) and running cap. The numbers
  are test values worked out from the arguments.
- GET /v1/models, and streaming POST /v1/completions: max_tokens one-character chunks, --token-delay apart, then a
  usage chunk (prompt_tokens = len(prompt ids)) if the request asks for it (stream_options.include_usage, as
  bench/client.py does; SGLang's native client doesn't, and reads choices[0] in every chunk), and [DONE]: the SSE
  shape the OpenAI servers send.
- POST /v1/chat/completions, not streamed (E0, e0/chat_client.py): max_tokens made-up tokens per reply, the same on
  both stacks for a given prompt, each with its logprob and top_logprobs (chosen -0.1, its alternative -1.6), and
  usage.prompt_tokens = the length of the --model folder's chat template applied to the messages (as a server that
  applies it reports). FAKE_E0_TIE="<prompt prefix>@@<k>": at token k both stacks have a 0.2-nat gap and SGLang takes
  the other token (a near tie), then continues differently. FAKE_E0_DIFF="<prompt prefix>@@<k>": SGLang takes a token
  that was nobody's alternative at k (investigate). Test values only.
- Drives the fake amd-smi through $FAKE_GPU_STATE: busy-<pid> while up, `active` touched on every chunk.
- FAKE_ERROR_ONCE=<marker file>: the first request after start returns HTTP 500 if the marker doesn't exist, and creates
  it (so a run fails once and its re-run passes). FAKE_PREEMPT=1 prints a preemption warning per request.
"""
import argparse
import asyncio
import hashlib
import json
import os
import pathlib
import signal
import sys
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()
A = None
STATE = pathlib.Path(os.environ.get("FAKE_GPU_STATE", "/tmp/fake-gpu"))
ERR_ONCE = os.environ.get("FAKE_ERROR_ONCE")


def touch():
    (STATE / "active").touch()


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "m", "object": "model"}]}


@app.post("/v1/completions")
async def completions(req: Request):
    body = await req.json()
    if ERR_ONCE and not os.path.exists(ERR_ONCE):
        pathlib.Path(ERR_ONCE).touch()
        print("ERROR fake: failing one request on purpose (FAKE_ERROR_ONCE)", flush=True)
        return JSONResponse({"error": "fake failure"}, status_code=500)
    if os.environ.get("FAKE_PREEMPT") == "1":
        print("WARNING fake: Sequence group 0 is preempted by PreemptionMode.RECOMPUTE", flush=True)
    n_in, n_out = len(body["prompt"]), int(body["max_tokens"])

    async def gen():
        for _ in range(n_out):
            touch()
            yield "data: " + json.dumps({"choices": [{"index": 0, "text": "x"}]}) + "\n\n"
            await asyncio.sleep(A.token_delay)
        if (body.get("stream_options") or {}).get("include_usage"):
            usage = {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}
            yield "data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


TOK = {}


def template_tokens(messages, kwargs):
    """The messages' token count with the --model folder's chat template (add_generation_prompt), as a server that
    applied it would report."""
    from transformers import AutoTokenizer
    tok = TOK.get("t") or AutoTokenizer.from_pretrained(A.model)
    TOK["t"] = tok
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **kwargs)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return len(ids)


def fake_case(text, var):
    """The k of FAKE_E0_TIE / FAKE_E0_DIFF ("<prompt prefix>@@<k>") if this prompt is the one named, else None."""
    v = os.environ.get(var, "")
    if "@@" in v:
        prefix, k = v.rsplit("@@", 1)
        if text.startswith(prefix):
            return int(k)
    return None


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    touch()
    text = body["messages"][-1]["content"]
    n, top = int(body.get("max_tokens") or 16), int(body.get("top_logprobs") or 0)
    h = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    tie, diff, sg = fake_case(text, "FAKE_E0_TIE"), fake_case(text, "FAKE_E0_DIFF"), A.stack == "sglang"
    toks, content = [], []
    for i in range(n):
        a, b, lp, alt = f" w{(h + i) % 997}", f" v{(h + i) % 997}", -0.1, -1.6
        if tie is not None and i == tie:
            lp, alt = -0.7, -0.9
            if sg:
                a, b = b, a
        elif sg and diff is not None and i == diff:
            a, b = f" z{(h + i) % 997}", f" y{(h + i) % 997}"
        if sg and ((tie is not None and i > tie) or (diff is not None and i > diff)):
            a, b = f" u{(h + i) % 997}", f" t{(h + i) % 997}"
        toks.append(a)
        tl = [{"token": a, "logprob": lp, "bytes": list(a.encode())}, {"token": b, "logprob": alt, "bytes": list(b.encode())}]
        content.append({"token": a, "logprob": lp, "bytes": list(a.encode()), "top_logprobs": tl[:top]})
        await asyncio.sleep(A.token_delay)
    pt = template_tokens(body["messages"], body.get("chat_template_kwargs") or {})
    return {"id": "fake-chat", "object": "chat.completion", "model": body.get("model", "m"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(toks)},
                         "logprobs": {"content": content} if body.get("logprobs") else None, "finish_reason": "length"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": n, "total_tokens": pt + n}}


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True, choices=("vllm", "sglang"))
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", help="the model folder (its chat template, for /v1/chat/completions)")
    ap.add_argument("--kv-bytes-per-token", type=int, required=True)
    ap.add_argument("--ssm-bytes-per-seq", type=int, default=0)
    ap.add_argument("--conv-bytes-per-seq", type=int, default=0)
    ap.add_argument("--pool-bytes", type=int, help="vLLM: the KV pool")
    ap.add_argument("--kv-tokens", type=int, help="SGLang: the token pool")
    ap.add_argument("--state-slots", type=int, help="SGLang, hybrid model: the state pool")
    ap.add_argument("--prefix-off", action="store_true")
    ap.add_argument("--load-s", type=float, default=2.0)
    ap.add_argument("--token-delay", type=float, default=0.001)
    A = ap.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    busy = STATE / f"busy-{os.getpid()}"
    busy.touch()
    signal.signal(signal.SIGTERM, lambda *_: (busy.unlink(missing_ok=True), sys.exit(0)))
    print(f"INFO fake {A.stack} stand-in: loading (pid {os.getpid()})", flush=True)
    time.sleep(A.load_s)
    # the KV capacity lines, in the shape of vLLM 0.34.0's and SGLang 1.0.0's (kv_rule.py parses them); every number is
    # a test value derived from the arguments, not either stack's logic
    gib, kvb, sb = 2 ** 30, A.kv_bytes_per_token, A.ssm_bytes_per_seq + A.conv_bytes_per_seq
    if A.stack == "vllm":
        if sb:
            print(f"INFO fake: Mamba cache mode is set to '{'none' if A.prefix_off else 'align'}' (test value)", flush=True)
        print(f"INFO fake: Available KV cache memory: {A.pool_bytes / gib:.2f} GiB", flush=True)
        print(f"INFO fake: GPU KV cache size: {A.pool_bytes // kvb:,} tokens", flush=True)
        print(f"INFO fake: Maximum concurrency for 4,096 tokens per request: {A.pool_bytes / (4096 * kvb + sb):.2f}x",
              flush=True)
    else:
        n = A.kv_tokens
        print(f"INFO fake: KV Cache is allocated. dtype: torch.bfloat16, #tokens: {n}, "
              f"K size: {n * kvb / 2 / gib:.2f} GB, V size: {n * kvb / 2 / gib:.2f} GB", flush=True)
        running = 2048
        if A.state_slots is not None:
            s1 = A.state_slots + 1
            print(f"INFO fake: Mamba Cache is allocated. max_mamba_cache_size: {A.state_slots}, "
                  f"conv_state size: {s1 * A.conv_bytes_per_seq / gib:.2f}GB, ssm_state size: "
                  f"{s1 * A.ssm_bytes_per_seq / gib:.2f}GB intermediate_ssm_state_cache size: 0.00GB ", flush=True)
            running = A.state_slots if A.prefix_off else A.state_slots // 3
        print(f"INFO fake: max_total_num_tokens={n}, chunked_prefill_size=2048, max_prefill_tokens=16384, "
              f"max_running_requests={running}, context_len=4096, available_gpu_mem=10.00 GB", flush=True)
    try:
        uvicorn.run(app, host="127.0.0.1", port=A.port, timeout_keep_alive=5, log_level="warning")
    finally:
        busy.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
