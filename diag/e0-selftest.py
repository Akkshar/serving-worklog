"""Made-up E0 data to exercise analysis/e0.py's code paths (no GPU, no server). Never written under data/.
M1: prompt 3 a near-tie swap at token 5, prompt 4 a clear-gap divergence at token 0, prompt 5 SGLang one token short, prompt 7 an exact tie listed in the other order, prompt 8 a swap with a clear gap,
prompt 6 SGLang's prompt_tokens off by one (template check), everything else identical. M2: all identical.
Expected: M1 match 15/20 (near tie: 3 and the exact tie 7; investigate: 4, 5 (length) and 8 (swap, 1.5-nat gaps); prompt 6 matches but fails the template check), template M1 sglang 19/20, all tokens top-1 everywhere; M2 match 20/20.
Usage (WSL, from analysis/): ~/serving-worklog/.venv-vllm/bin/python ../diag/e0-selftest.py /tmp/e0-selftest/data ../e0/prompts.json
  then E0_DIR=/tmp/e0-selftest/data E0_PROMPTS=../e0/prompts.json DERIVED_DIR=/tmp/e0-selftest/out .../python e0.py
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "analysis"))  # the workspace analysis/ or the repo's
import e0  # noqa: E402

out, prompts = pathlib.Path(sys.argv[1]), json.loads(pathlib.Path(sys.argv[2]).read_text())["prompts"]
MP = {"M1": str(pathlib.Path.home() / "models/Qwen3-1.7B"), "M2": str(pathlib.Path.home() / "models/Qwen2.5-7B-Instruct-AWQ")}


def tok(t, lp, alt, alt_lp):
    return {"token": t, "logprob": lp, "bytes": list(t.encode()), "top_logprobs": [
        {"token": t, "logprob": lp, "bytes": list(t.encode())}, {"token": alt, "logprob": alt_lp, "bytes": list(alt.encode())}]}


def response(words, pt):
    content = [tok(w, -0.1, w + "x", -3.0) for w in words]
    return {"choices": [{"message": {"content": "".join(words)}, "finish_reason": "length",
                         "logprobs": {"content": content}}], "usage": {"prompt_tokens": pt, "completion_tokens": len(words)}}


for m in ("M1", "M2"):
    for s in ("vllm", "sglang"):
        d = out / f"20261206T000000Z-{s}-{m}-E0"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "responses.jsonl", "w") as f:
            for i, p in enumerate(prompts, 1):
                words = [f" w{j}" for j in range(32)]
                pt = e0.template_len(MP[m], p["text"])
                r = response(words, pt)
                c = r["choices"][0]["logprobs"]["content"]
                if m == "M1" and s == "sglang":
                    if i == 3:   # near tie: top 2 swapped, gaps 0.1 (vLLM) and 0.05 (SGLang)
                        c[5] = tok(" alt", -0.70, " w5", -0.75)
                    if i == 4:   # clear gap
                        c[0] = tok(" other", -0.05, " w0", -4.0)
                    if i == 5:   # one token short
                        del c[-1]
                    if i == 6:   # template off by one
                        r["usage"]["prompt_tokens"] = pt + 1
                    if i == 7:   # exact tie listed in the other order (as SGLang did on e0-02 in --test)
                        c[2] = {"token": " A", "logprob": -0.8333, "bytes": [], "top_logprobs": [
                            {"token": " w2", "logprob": -0.8333, "bytes": []}, {"token": " A", "logprob": -0.8333, "bytes": []}]}
                    if i == 8:   # swap with a clear gap: investigate
                        c[3] = tok(" B", -0.10, " w3", -1.60)
                    r["choices"][0]["message"]["content"] = "".join(t["token"] for t in c)
                if m == "M1" and s == "vllm" and i == 3:  # vLLM side of the near tie: w5 over alt by 0.1
                    c[5] = tok(" w5", -0.60, " alt", -0.70)
                if m == "M1" and s == "vllm" and i == 7:  # vLLM side of the exact tie: w2 over A by exactly 0.25
                    c[2] = tok(" w2", -0.6726, " A", -0.9226)
                if m == "M1" and s == "vllm" and i == 8:  # vLLM side of the clear-gap swap
                    c[3] = tok(" w3", -0.20, " B", -1.70)
                if m == "M1" and s == "vllm":
                    r["choices"][0]["message"]["content"] = "".join(t["token"] for t in c)
                f.write(json.dumps({"id": p["id"], "status": 200, "elapsed_s": 0.1, "request": {}, "response": r}) + "\n")
        (d / "run.json").write_text(json.dumps({
            "run_id": d.name, "experiment": "E0", "test": False, "stack": s, "model": m, "model_path": MP[m],
            "client_exit": 0, "responses": len(prompts), "prompt_limit": 0, "server_ready_s": 1.0}))
print("made-up E0 data in", out)
