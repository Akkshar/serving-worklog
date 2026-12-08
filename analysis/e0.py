#!/usr/bin/env python3
"""#7 serving worklog, E0: sanity (PROTOCOL section 6). Reads data/e0/<run>/run.json and responses.jsonl (written by
e0/run-e0.sh, one run per model and stack); writes data/derived/e0.csv (per model and prompt) and e0.md.

Checks per (model, stack), over the 20 prompts of e0/prompts.json:
- answers: HTTP 200, a non-empty reply and at least one generated token, for every prompt;
- chat template applied: the server's usage.prompt_tokens equals the length of the model's own chat template for that
  prompt (tokenizer.apply_chat_template with add_generation_prompt and enable_thinking False, from the model folder the
  server loaded), and no reply of a thinking model (THINKING: M1; M3 in part 2) contains "<think>";
- coherent: read by eye. e0.md lists every reply, and the verdict is written in docs/step0-log.md.
E0 passes when all three hold for every (model, stack).

Part 2 (PLATFORM=mi300x; mi300x/harness/run-e0-mi300x.sh): data/e0-mi300x -> data/derived-mi300x, models M2 and M3.
The template lengths come from each run folder's template.json, written on the VM by mi300x/harness/e0_template.py
(template_len's call, run in the vLLM image, as part 1 ran it with the vLLM venv), because M3 isn't on the laptop. Both
stacks' runs of a model must agree on them. A model with no run at all is reported, and the script exits 1
(incomplete), as e1.py and e2.py do.

Match rate, per model: the share of the 20 prompts whose first 32 generated tokens are identical on both stacks.
Tokens are compared as the servers' logprob token strings: both decode each token id with the model's tokenizer, and
SGLang's chat endpoint can't return the ids themselves. The reply texts must be identical too.
Each mismatch is classed at its first differing token k (the tokens before k are identical on both stacks):
- near tie: at k, each stack chose the token that was the other stack's best alternative, and on each stack the gap
  (chosen logprob minus its best alternative's) is at most TIE_NATS. Different kernels round differently; this is
  that. TIE_NATS = 0.5: M1's logits are bf16, and in the --test run every gap was a multiple of 0.125 nats with
  0.25 the smallest non-zero one, so one rounding step per logit can move a gap by 0.25-0.5. The chosen token is the
  one the stack generated, not the first of its listed top 2: with an exact tie the list can put the other token
  first (seen in the --test run, SGLang M1, e0-02: "The" and "A" both -0.8333).
- investigate: anything else, including replies of different length. It points to a configuration difference and is
  looked into before E4.
The match rate is reported, not thresholded: PROTOCOL sets no threshold.
Also reported, not a check: whether every generated token had its step's highest logprob (greedy decoding, as sent).
Logprobs are compared with a 1e-6 tolerance (TOL), so a gap that is exactly TIE_NATS in float arithmetic counts.
A configuration run more than once counts with its latest complete run; e0.md lists every run folder.
"""
import json
import os
import pathlib
import sys

from common import DERIVED, MODELS, PART2, REPO, STACKS, write_csv

# E0_DIR and E0_PROMPTS only for trying the script on made-up data; run.sh never sets them
E0_NAME = "data/e0-mi300x" if PART2 else "data/e0"
E0 = pathlib.Path(os.environ.get("E0_DIR", REPO / E0_NAME))
PROMPTS = pathlib.Path(os.environ.get("E0_PROMPTS", REPO / "e0/prompts.json"))
N_PROMPTS = 20
N_TOKENS = 32
TIE_NATS = 0.5  # the user's decision, 2026-12-06 19:15: two bf16 logit steps (0.25 each at M1's logit sizes)
TOL = 1e-6
THINKING = ("M1", "M3")  # Qwen3 models think by default; with thinking off, none of their replies may contain "<think>"


def reply_of(rec):
    """(text, tokens, top2 per token, finish_reason, prompt_tokens, completion_tokens, chosen logprob per token) of one
    recorded response. top2 is the server's top-2 list as sent, ordered by logprob (ties keep the server's order)."""
    r = rec["response"]
    ch = (r.get("choices") or [{}])[0]
    content = ((ch.get("logprobs") or {}).get("content")) or []
    toks = [c["token"] for c in content]
    top2 = [sorted(c.get("top_logprobs") or [], key=lambda t: -t["logprob"])[:2] for c in content]
    lps = [c.get("logprob") for c in content]
    u = r.get("usage") or {}
    return ((ch.get("message") or {}).get("content") or "", toks, top2, ch.get("finish_reason"),
            u.get("prompt_tokens"), u.get("completion_tokens"), lps)


def chosen_and_alt(rp, k):
    """(chosen token, its logprob, best alternative token, its logprob) at position k, or None without an alternative."""
    tok, lp = rp[1][k], rp[6][k]
    alts = [t for t in rp[2][k] if t["token"] != tok]
    if lp is None or not alts:
        return None
    return tok, lp, alts[0]["token"], alts[0]["logprob"]


def template_len(model_path, text):
    from transformers import AutoTokenizer
    tok = template_len.cache.get(model_path) or AutoTokenizer.from_pretrained(model_path)
    template_len.cache[model_path] = tok
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                  enable_thinking=False)
    if hasattr(ids, "keys"):  # transformers 5 returns a BatchEncoding
        ids = ids["input_ids"]
    return len(ids)


template_len.cache = {}


def classify(a, b):
    """Compare two replies' tokens. Returns (match, k, class, gap_a, gap_b)."""
    ta, tb = a[1][:N_TOKENS], b[1][:N_TOKENS]
    if ta == tb and a[0] == b[0]:
        return True, None, "", None, None
    k = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
    if k >= min(len(ta), len(tb)):
        return False, k, "investigate (length)" if len(ta) != len(tb) else "investigate (text)", None, None
    ca, cb = chosen_and_alt(a, k), chosen_and_alt(b, k)
    if ca is None or cb is None:
        return False, k, "investigate (no alternative)", None, None
    gap_a, gap_b = ca[1] - ca[3], cb[1] - cb[3]
    swap = ca[0] == cb[2] and cb[0] == ca[2]
    near = swap and max(gap_a, gap_b) <= TIE_NATS + TOL
    return False, k, "near tie" if near else "investigate", round(gap_a, 4), round(gap_b, 4)


def md_text(s):
    return s.replace("|", "\\|").replace("\n", " ⏎ ").strip()


def main():
    prompts = json.loads(PROMPTS.read_text())["prompts"]
    if len(prompts) != N_PROMPTS:
        sys.exit(f"e0/prompts.json has {len(prompts)} prompts, expected {N_PROMPTS}")
    if not E0.exists():
        sys.exit(f"E0: no data in {E0} yet")
    runs, folders, seen = {}, [], set()
    for d in sorted(p for p in E0.iterdir() if p.is_dir()):
        rj = d / "run.json"
        run = json.loads(rj.read_text()) if rj.exists() else {}
        seen.add(run.get("model"))
        complete = (run.get("experiment") == "E0" and not run.get("test") and run.get("client_exit") == 0
                    and run.get("responses") == N_PROMPTS and run.get("prompt_limit") == 0)
        folders.append((d.name, "complete" if complete else "incomplete"))
        if complete:
            runs[(run["model"], run["stack"])] = (d, run)  # sorted by name = time, so the latest wins
    # part 2: the models with any run folder (a budget cut may drop M3; it is reported below, not a crash)
    models = [m for m in MODELS if m in seen] if PART2 else list(MODELS)
    absent = [m for m in MODELS if m not in models]
    if not models:
        sys.exit(f"E0: no run in {E0} yet")
    missing = [f"{m} {s}" for m in models for s in STACKS if (m, s) not in runs]
    if missing:
        sys.exit(f"E0: no complete run for {', '.join(missing)}")

    replies, checks, tpl_seen, tpl_files, no_tpl = {}, {}, {}, {}, []
    for (m, s), (d, run) in runs.items():
        recs = {r["id"]: r for r in map(json.loads, open(d / "responses.jsonl"))}
        if PART2:  # the VM's template lengths (e0_template.py), M3's tokenizer being there only
            tp = d / "template.json"
            tpl_files[d.name] = json.loads(tp.read_text()) if tp.exists() else {}
            if not tp.exists():
                no_tpl.append(d.name)
        ans = tpl = greedy = 0
        for p in prompts:
            rec = recs.get(p["id"])
            rp = reply_of(rec) if rec else ("", [], [], None, None, None, [])
            replies[(m, s, p["id"])] = rp
            text, toks, top2, _, pt, ct, lps = rp
            if rec and rec["status"] == 200 and text.strip() and (ct or 0) >= 1:
                ans += 1
            want = (tpl_files[d.name].get("tokens", {}).get(p["id"]) if PART2
                    else template_len(run["model_path"], p["text"]))
            tpl_seen.setdefault((m, p["id"]), set()).add(want)
            replies[(m, "template", p["id"])] = want
            if want is not None and pt == want and not (m in THINKING and "<think>" in text):
                tpl += 1
            if toks and all(lp is not None and t2 and lp >= t2[0]["logprob"] - TOL for lp, t2 in zip(lps, top2)):
                greedy += 1
        checks[(m, s)] = {"answers": ans, "template": tpl, "greedy": greedy, "run_id": d.name,
                          "ready_s": run["server_ready_s"]}

    tpl_disagree = sorted(k for k, v in tpl_seen.items() if len(v) > 1)
    rows, summary = [], {}
    for m in models:
        matched, classes = 0, {}
        for p in prompts:
            a, b = replies[(m, "vllm", p["id"])], replies[(m, "sglang", p["id"])]
            match, k, cls, ga, gb = classify(a, b)
            matched += match
            if cls:
                classes[cls] = classes.get(cls, 0) + 1
            rows.append({"model": m, "prompt_id": p["id"], "kind": p["kind"], "match": match, "first_diff": k,
                         "class": cls, "gap_vllm": ga, "gap_sglang": gb,
                         "template_tokens": replies[(m, "template", p["id"])],
                         "prompt_tokens_vllm": a[4], "prompt_tokens_sglang": b[4],
                         "tokens_vllm": len(a[1]), "tokens_sglang": len(b[1]),
                         "finish_vllm": a[3], "finish_sglang": b[3], "reply_vllm": a[0], "reply_sglang": b[0]})
        summary[m] = (matched, classes)
    write_csv(DERIVED / "e0.csv", rows)

    ok = all(c["answers"] == N_PROMPTS and c["template"] == N_PROMPTS for c in checks.values()) and not tpl_disagree
    src = "`data/e0-mi300x` (mi300x/harness/run-e0-mi300x.sh)" if PART2 else "`data/e0` (e0/run-e0.sh)"
    md = ["# E0 on MI300X: sanity" if PART2 else "# E0: sanity", "",
          f"Generated by `analysis/e0.py` from {src}. Each stack and model got the {N_PROMPTS} prompts "
          "of `e0/prompts.json` as single chat messages, one at a time: greedy, neutral sampling, at most "
          f"{N_TOKENS} tokens, thinking off. PROTOCOL section 6.", "",
          "## Checks", "",
          "| Model | Stack | Answers | Template applied | All tokens top-1 | Server ready s | Run |",
          "|---|---|---|---|---|---|---|"]
    for m in models:
        for s in STACKS:
            c = checks[(m, s)]
            md.append(f"| {m} | {s} | {c['answers']}/{N_PROMPTS} | {c['template']}/{N_PROMPTS} | "
                      f"{c['greedy']}/{N_PROMPTS} | {c['ready_s']} | `{c['run_id']}` |")
    md += ["", f"Answers and template: **{'pass' if ok else 'FAIL'}**. Coherence is judged by eye from the replies "
           "below; the verdict is in docs/step0-log.md."]
    if PART2:
        vers = sorted({t.get("transformers", "?") for t in tpl_files.values() if t})
        md += ["", "Template lengths: computed on the VM by `mi300x/harness/e0_template.py` in the vLLM image "
               f"(transformers {', '.join(vers) or 'none'}), from the model folder the servers loaded; one "
               "`template.json` per run. Part 1 computed them here, but M3 isn't on the laptop."]
    if no_tpl:
        md += ["", "**No template.json** (template check failed) in: " + ", ".join(f"`{n}`" for n in no_tpl)]
    if tpl_disagree:
        md += ["", "**The two stacks' runs disagree on the template length** for: " +
               ", ".join(f"{m} {pid}" for m, pid in tpl_disagree)]
    if absent:
        md += ["", f"No E0 run yet for {', '.join(absent)}: E0 is incomplete."]
    md += ["", "## Match rate", "",
           f"Prompts whose first {N_TOKENS} generated tokens and reply text are identical on both stacks. A mismatch is "
           f"a near tie when, at the first differing token, each stack chose the token that was the other's best "
           f"alternative and both gaps (chosen minus best alternative logprob) are at most {TIE_NATS} nats; anything "
           f"else is marked investigate.", "",
           "| Model | Match | Near tie | Investigate |", "|---|---|---|---|"]
    for m in models:
        matched, classes = summary[m]
        inv = sum(v for k, v in classes.items() if k.startswith("investigate"))
        md.append(f"| {m} | {matched}/{N_PROMPTS} | {classes.get('near tie', 0)} | {inv} |")
    mism = [r for r in rows if not r["match"]]
    if mism:
        md += ["", "| Model | Prompt | First differing token | Class | Gap vLLM | Gap SGLang |", "|---|---|---|---|---|---|"]
        dash = lambda x: "–" if x is None else x
        md += [f"| {r['model']} | {r['prompt_id']} | {r['first_diff']} | {r['class']} | {dash(r['gap_vllm'])} | "
               f"{dash(r['gap_sglang'])} |" for r in mism]
    md += ["", "## Replies", ""]
    for m in models:
        md += [f"### {m}", ""]
        for r in (x for x in rows if x["model"] == m):
            if r["match"]:
                md.append(f"- **{r['prompt_id']}** (same on both): {md_text(r['reply_vllm'])}")
            else:
                md.append(f"- **{r['prompt_id']}** vLLM: {md_text(r['reply_vllm'])}")
                md.append(f"  SGLang: {md_text(r['reply_sglang'])}")
        md.append("")
    md += ["## Run folders", ""] + [f"- `{n}`: {st}" for n, st in folders] + [""]
    (DERIVED / "e0.md").write_text("\n".join(md))
    print(f"e0: answers+template {'pass' if ok else 'FAIL'}; match " +
          ", ".join(f"{m} {summary[m][0]}/{N_PROMPTS}" for m in models) + " -> e0.csv, e0.md" +
          (f"; no run for {', '.join(absent)} (incomplete)" if absent else ""))
    if absent:
        sys.exit(1)


if __name__ == "__main__":
    main()
