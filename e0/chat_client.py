#!/usr/bin/env python3
"""#7 serving worklog, E0 client (PROTOCOL section 6). Sends each prompt of prompts.json, one at a time, to
/v1/chat/completions as a single user message, and writes the server's whole response to responses.jsonl.

Per request: bench/client.py's greedy, neutral sampling (imported, not copied), max_tokens 32, no streaming, logprobs
with the top 2 alternatives for every generated token, and chat_template_kwargs {"enable_thinking": false}. Qwen3
thinks by default; Qwen2.5's template ignores the flag. Nothing else is set, so the server's own chat template is
what gets tested. One request at a time, so every reply is decoded at batch size 1 on both stacks.
The checks and the match rule are analysis/e0.py's; this script only records.
Usage: chat_client.py --base-url http://127.0.0.1:8000 --prompts prompts.json --out-dir DIR [--limit N]
"""
import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path.home() / "serving-worklog/bench"))
from client import SAMPLING  # noqa: E402  the harness's sampling, unchanged

MAX_TOKENS = 32
TOP_LOGPROBS = 2
TIMEOUT_S = 120


def ask(url, text):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": MAX_TOKENS, **SAMPLING,
            "stream": False, "logprobs": True, "top_logprobs": TOP_LOGPROBS,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            status, resp = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, resp = e.code, {"error_text": e.read().decode("utf-8", "replace")[:4000]}
    except Exception as e:  # noqa: BLE001  recorded, and the run counts as failed
        status, resp = None, {"error_text": repr(e)}
    return body, status, round(time.time() - t0, 3), resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (the --test run)")
    a = ap.parse_args()
    prompts = json.loads(pathlib.Path(a.prompts).read_text())["prompts"]
    if a.limit:
        prompts = prompts[:a.limit]
    url = a.base_url.rstrip("/") + "/v1/chat/completions"
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok = 0
    with open(out / "responses.jsonl", "w") as f:
        for p in prompts:
            body, status, elapsed, resp = ask(url, p["text"])
            f.write(json.dumps({"id": p["id"], "status": status, "elapsed_s": elapsed, "request": body,
                                "response": resp}) + "\n")
            f.flush()
            reply = ""
            if status == 200:
                ok += 1
                reply = (resp.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            else:
                reply = resp.get("error_text", "")[:200]
            print(f"{p['id']} status {status} {elapsed:.2f} s: {reply[:100]!r}", flush=True)
    print(f"E0 client: {ok} of {len(prompts)} answered with HTTP 200")
    sys.exit(0 if ok == len(prompts) else 1)


if __name__ == "__main__":
    main()
