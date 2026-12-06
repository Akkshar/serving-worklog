#!/usr/bin/env bash
# Commit E0 to the LOCAL ~/serving-worklog repo (local commits only, no push, no tag, no attribution lines; there is no
# remote). Run only with the user's go-ahead for these commits. Two commits, stopping at the first surprise:
#   1. data/e0: the 4 complete E0 runs, unedited (16 files), with the runner fix in e0/run-e0.sh and this script. The
#      first attempt's failed preflight left an empty folder (20261206T134612Z-sglang-M1-E0), which git can't track;
#      it stays on disk;
#   2. analysis/run.sh on the then clean tree, and its new outputs (data/derived/e0.csv, e0.md, MANIFEST.json) with
#      docs/step0-log.md. e0.csv and e0.md must come out byte-identical to the 2026-12-06 19:30 preview
#      (DERIVED_DIR=/tmp/e0-preview; hashes pinned below), and every E1, E2 and E3 output and chart identical to HEAD.
# The data must be the data that was previewed: the data/e0 file hashes are pinned below, as is the runner's.
# Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e0.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
DATA_SHA=9638c5497990bdca6c8b585c943988258dcb8d7dfbc95080bfd11c9db8bbfdeb    # data/e0: sha256 of the sorted file sha256s
RUNNER_SHA=1e4539fdcfed9dab3151db08463c51cf3e4d81f38d20c77fbdcd130511bcc469  # e0/run-e0.sh with the 19:17 fix
CSV_SHA=6f1186e16693e043f6fae86d6b576b26473d94aea98c8d0d08a789ae059bda45     # the 19:30 preview's e0.csv
MD_SHA=d148a304199a83b63ac8851535ca514c187c9ed12144269bdeb62a6ce2b2fb8f      # the 19:30 preview's e0.md
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in ee11d85*) ;; *) echo "HEAD is not the E0 pre-registration commit ee11d85; stopping"; exit 4;; esac
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }

# --- what is changed must be exactly what this script expects
st="$(git status --porcelain --untracked-files=all | { grep -v '^?? data/e0/' || true; } | sort | tr '\n' ' ')"
[ "$st" = " M e0/run-e0.sh " ] || { echo "unexpected changes in the repo: $st; stopping"; exit 7; }
[ "$(sha256sum < e0/run-e0.sh | cut -c1-64)" = "$RUNNER_SHA" ] || { echo "e0/run-e0.sh is not the runner that made the data; stopping"; exit 9; }
for f in e0/run-e0.sh e0/chat_client.py e0/prompts.json analysis/*.py analysis/*.sh; do
  cmp -s "$W/$f" "$f" || { echo "$f differs from the workspace copy; stopping"; exit 9; }
done
[ "$(cd "$W/analysis" && ls *.py *.sh | sort)" = "$(cd analysis && ls *.py *.sh | sort)" ] || { echo "analysis file sets differ; stopping"; exit 9; }
git diff --quiet HEAD -- bench analysis e0/chat_client.py e0/prompts.json || { echo "bench, analysis or e0 inputs differ from HEAD; stopping"; exit 9; }

# --- 1. E0 raw data and the runner fix
mapfile -t runs < <(find data/e0 -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
[ "${#runs[@]}" = 5 ] || { echo "expected 5 data/e0 folders (4 runs, 1 empty), found ${#runs[@]}; stopping"; exit 8; }
[ -z "$(find data/e0 -mindepth 1 -maxdepth 1 ! -type d)" ] || { echo "data/e0 holds something other than folders; stopping"; exit 8; }
complete=(); empty=()
for d in "${runs[@]}"; do
  case "$d" in 20261206T*Z-vllm-M[12]-E0|20261206T*Z-sglang-M[12]-E0) ;; *) echo "unexpected folder $d; stopping"; exit 8;; esac
  if [ -z "$(ls -A "data/e0/$d")" ]; then empty+=("$d"); continue; fi
  [ "$(ls -A "data/e0/$d" | tr '\n' ' ')" = "client.log responses.jsonl run.json server.log " ] \
    || { echo "$d: unexpected files; stopping"; exit 8; }
  python3 - "data/e0/$d" <<'PY' || { echo "$d is not a complete E0 run; stopping"; exit 8; }
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
r = json.loads((d / "run.json").read_text())
recs = [json.loads(line) for line in open(d / "responses.jsonl")]
ok = (r.get("experiment") == "E0" and not r.get("test") and r.get("client_exit") == 0 and r.get("responses") == 20
      and r.get("prompt_limit") == 0 and r.get("run_id") == d.name
      and len(recs) == 20 and all(x.get("status") == 200 for x in recs))
sys.exit(0 if ok else 1)
PY
  complete+=("${d#*Z-}")
done
[ "$(printf '%s\n' "${complete[@]}" | sort | tr '\n' ' ')" = "sglang-M1-E0 sglang-M2-E0 vllm-M1-E0 vllm-M2-E0 " ] \
  || { echo "complete runs are not one per model and stack: ${complete[*]}; stopping"; exit 8; }
[ "${empty[*]}" = "20261206T134612Z-sglang-M1-E0" ] || { echo "empty folders are not the expected one: ${empty[*]}; stopping"; exit 8; }
got="$(find data/e0 -type f -printf '%P\n' | sort | (cd data/e0 && xargs sha256sum) | sha256sum | cut -c1-64)"
[ "$got" = "$DATA_SHA" ] || { echo "data/e0 is not the data previewed at 19:30; stopping"; exit 8; }
echo "== data/e0: 4 complete runs (one per model and stack), 1 empty folder (untrackable), files as previewed"

cp -p "$W/diag/commit-e0.sh" diag/commit-e0.sh
git add -- data/e0 e0/run-e0.sh diag/commit-e0.sh
n="$(git diff --cached --name-only | wc -l)"
[ "$n" = 18 ] || { echo "expected 18 staged files (16 data, runner, script), found $n; unstaging and stopping"; git reset -q; exit 8; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Add E0 raw data: 4 complete runs, and the runner's resume fix

data/e0 gains the 4 E0 runs of 2026-12-06 19:15-19:26 (IST), unedited: M1 vLLM, M1 SGLang, M2 SGLang and M2
vLLM. Each holds run.json, responses.jsonl (all 20 prompts answered, HTTP 200), client.log and server.log, and
each run.json has client_exit 0, responses 20 and prompt_limit 0.

The first attempt (19:15) completed M1 vLLM, then stopped at M1 SGLang's preflight: free memory read 7865 MiB,
under the 7914 MiB floor, just after the vLLM server stopped; it was back to 8017 MiB by 19:17. The stop left an
empty folder, 20261206T134612Z-sglang-M1-E0, which git can't track; it stays on disk, unedited.

e0/run-e0.sh was changed after that stop (saved 19:17:10; its comment says 19:20, which is 3 minutes late) and
the resumed run (19:17:18) used it:
- a failed preflight is checked again every 30 s, up to 7 checks (3 min); the floor and the checks themselves
  are unchanged;
- a configuration that already has a complete run in data/e0 is skipped, so the runner can resume;
- the run folder is made only once the preflight passes.
So M1 vLLM ran with ee11d85's runner (sha256 d20c8ef2...) and the other three with this one (1e4539fd...); each
run.json records the hash it ran with, which is why the file is committed byte-for-byte as it ran. prompts.json,
chat_client.py, bench/servers.sh and bench/client.py are the same in all 4 runs. E0 times nothing, so the
longer wait changes no result. diag/commit-e0.sh makes these commits.
EOF
echo "== committed $(git rev-parse --short HEAD) (raw data and runner fix)"

# --- 2. run.sh on the clean tree, then its outputs
bash "$W/analysis/run.sh"
[ "$(sha256sum < data/derived/e0.csv | cut -c1-64)" = "$CSV_SHA" ] && [ "$(sha256sum < data/derived/e0.md | cut -c1-64)" = "$MD_SHA" ] \
  || { echo "e0.csv or e0.md differs from the 19:30 preview; stopping before commit 2"; exit 10; }
python3 - <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if m["repo_head"] != head or m["repo_dirty_outside_derived"]:
    sys.exit(f"MANIFEST: head {m['repo_head'][:7]} (HEAD {head[:7]}), dirty {m['repo_dirty_outside_derived']}; stopping")
if not {"e0.csv", "e0.md"} <= set(m["outputs"]):
    sys.exit("MANIFEST lists no e0 outputs; stopping")
print("== MANIFEST: clean tree at", head[:7])
PY
git diff --quiet HEAD -- data/derived docs/img ':!data/derived/MANIFEST.json' \
  || { echo "E1/E2/E3 outputs or charts changed; stopping"; exit 11; }
st="$(git status --porcelain --untracked-files=all | sort | tr '\n' ' ')"
[ "$st" = " M data/derived/MANIFEST.json ?? data/derived/e0.csv ?? data/derived/e0.md " ] \
  || { echo "unexpected changes after run.sh: $st; stopping"; exit 11; }
cp -p "$W/step0-log.md" docs/step0-log.md
git add -- data/derived/e0.csv data/derived/e0.md data/derived/MANIFEST.json docs/step0-log.md
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Add E0 analysis outputs

Built by analysis/run.sh on a clean tree; e0.py read the 4 complete runs in data/e0 (e0.md also lists the empty
folder, as incomplete). data/derived/MANIFEST.json records the commit and every script and output hash.
- data/derived: e0.csv (per model and prompt: match, first differing token, class, gaps, prompt tokens and
  both replies) and e0.md. Both are byte-identical to the 2026-12-06 19:30 preview, made outside the repo.
The E1, E2 and E3 outputs and charts are byte-identical to a50ebbb. docs/step0-log.md is brought up to date.

E0 (PROTOCOL section 6) passes. Every (model, stack) answered 20 of 20; the server's prompt_tokens equalled the
model's own chat-template length for all 80 requests, and no M1 reply holds "<think>". All 80 replies read as
coherent by eye (docs/step0-log.md). Every generated token was its step's top-1 (greedy, as sent).

Match rate: M1 19 of 20, M2 17 of 20. All 4 mismatches are near ties, none is marked investigate. At the first
differing token, gaps (chosen minus best alternative logprob, nats) on vLLM / SGLang:
- M1 e0-02, token 0, "The" / "A": 0.25 / 0.0 (an exact tie on SGLang);
- M2 e0-02, token 0, "Vir" / "The": 0.1094 / 0.0312;
- M2 e0-13, token 0, "Certainly" / "To": 0.0938 / 0.0938;
- M2 e0-16, token 7, "Wh" / "Br": 0.0 / 0.0156 (an exact tie on vLLM).
e0-15 (rewrite in a formal tone) ended at 16 tokens with the end-of-turn token on all 4, against prompts.json's
aim of more than 32; its 16 tokens are compared as they are, and match on both models.
EOF
echo "== committed $(git rev-parse --short HEAD) (outputs)"
echo "== log"; git log --oneline -n 4
echo "== left"; git status --short || true
