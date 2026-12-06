#!/usr/bin/env bash
# Pre-register E0 in the LOCAL ~/serving-worklog repo: one commit, before any E0 data exists (local only, no push, no
# tag, no attribution lines; there is no remote). Run only with the user's go-ahead for this commit.
#   - e0/prompts.json, e0/chat_client.py, e0/run-e0.sh: the 20 prompts, the chat client and the runner;
#   - analysis/e0.py (the checks and the match rule, near tie <= 0.5 nats) and analysis/run.sh (runs e0.py once
#     data/e0 exists; data/e0 joins data/raw in the never-changes check);
#   - diag/e0-selftest.py (made-up data for e0.py), this script, and docs/step0-log.md.
# Stops if HEAD isn't a50ebbb, the tree holds anything but the e0/ copies the --test run made, data/e0 exists, or
# e0.py doesn't give the self-test's expected result.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e0-prereg.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in a50ebbb*) ;; *) echo "HEAD is not the E3 outputs commit a50ebbb; stopping"; exit 4;; esac
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
st="$(git status --porcelain --untracked-files=all | sort | tr '\n' ' ')"
[ "$st" = "?? e0/chat_client.py ?? e0/prompts.json ?? e0/run-e0.sh " ] || [ -z "$st" ] \
  || { echo "unexpected changes in the repo: $st; stopping"; exit 7; }
[ ! -e data/e0 ] || { echo "data/e0 exists: E0 data before pre-registration; stopping"; exit 8; }

mkdir -p e0 analysis diag docs
cp -p "$W/e0/prompts.json" "$W/e0/chat_client.py" "$W/e0/run-e0.sh" e0/
cp -p "$W/analysis/e0.py" "$W/analysis/run.sh" analysis/
cp -p "$W/diag/e0-selftest.py" "$W/diag/commit-e0-prereg.sh" diag/
cp -p "$W/step0-log.md" docs/step0-log.md
git diff --quiet HEAD -- bench || { echo "bench/ differs from HEAD; stopping"; exit 9; }

# e0.py on made-up data must give the self-test's expected result (diag/e0-selftest.py's docstring)
t="$(mktemp -d)"; trap 'rm -rf "$t"' EXIT
(cd analysis && "$R/.venv-vllm/bin/python" ../diag/e0-selftest.py "$t/data" ../e0/prompts.json > /dev/null)
got="$(cd analysis && E0_DIR="$t/data" E0_PROMPTS=../e0/prompts.json DERIVED_DIR="$t" "$R/.venv-vllm/bin/python" e0.py)"
want="e0: answers+template FAIL; match M1 15/20, M2 20/20 -> e0.csv, e0.md"
[ "$got" = "$want" ] || { echo "self-test: got '$got', want '$want'; stopping"; exit 10; }
grep -q '^| M1 | e0-07 | 2 | near tie | 0.25 | 0.0 |$' "$t/e0.md" || { echo "self-test: exact tie not a near tie; stopping"; exit 10; }
grep -q '^| M1 | e0-08 | 3 | investigate | 1.5 | 1.5 |$' "$t/e0.md" || { echo "self-test: clear-gap swap not investigate; stopping"; exit 10; }
echo "== self-test as expected"

git add -- e0/prompts.json e0/chat_client.py e0/run-e0.sh analysis/e0.py analysis/run.sh diag/e0-selftest.py \
  diag/commit-e0-prereg.sh docs/step0-log.md
git diff --cached --stat
git commit -q -F - <<'EOF'
Pre-register E0: 20 chat prompts, the client and runner, and the match rule

E0 (PROTOCOL section 6) is fixed here, before any E0 data exists:
- e0/prompts.json: 20 hand-written English chat prompts (explanations, instructions, code, arithmetic,
  summarising, rewriting, creative writing, comparison, lists), each asking for more than 32 tokens;
- e0/chat_client.py: each prompt alone to /v1/chat/completions, with bench/client.py's greedy, neutral
  sampling (imported), max_tokens 32, the top-2 logprobs per token and enable_thinking false;
- e0/run-e0.sh: M1 vLLM, M1 SGLang, M2 SGLang, M2 vLLM, each started with the frozen servers.sh command after
  run.sh's GPU-clean preflight. There is no cooldown gate, as nothing is timed. Raw output goes to data/e0/;
  bench/ is read, not changed.
- analysis/e0.py: E0 passes when every (model, stack) answers 20 of 20 and its server's prompt_tokens equals
  the model's own chat-template length (and no M1 reply holds "<think>"), and the replies read as coherent by
  eye. Match rate per model = the share of prompts whose first 32 generated tokens (the logprob token
  strings; SGLang's chat endpoint returns no ids) and reply text are identical on both stacks. A mismatch is
  a near tie when, at the first differing token, each stack chose the other's best alternative and both
  gaps are at most 0.5 nats; anything else is marked investigate. The rate has no threshold. analysis/run.sh
  runs e0.py once data/e0 exists, and checks that data/e0 never changes, as it does for data/raw.

The near-tie bar is 0.5 nats because M1's logits are bf16. In the --test run (M1, both stacks, 2 prompts,
data/test), every chosen-vs-alternative gap was a multiple of 0.125 nats and the smallest non-zero one 0.25, so
one rounding step per logit can move a gap by 0.25-0.5. The same run showed SGLang listing an exact tie with
the unchosen token first, so the rule uses the token each stack generated. diag/e0-selftest.py checks e0.py
on made-up data, and this commit's script ran it first.
EOF
echo "== committed $(git rev-parse --short HEAD)"; git log --oneline -n 3; git status --short || true
