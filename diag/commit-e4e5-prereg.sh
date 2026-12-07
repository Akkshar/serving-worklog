#!/usr/bin/env bash
# Pre-register E4 + E5 (PROTOCOL v1.3) in the LOCAL ~/serving-worklog repo: one commit plus the tag protocol-v1.3,
# before any E4/E5 data exists (local only, no push; there is no remote; no attribution lines). Run only with the
# user's go-ahead for this commit.
#   - PROTOCOL.md v1.3 and the README status line;
#   - the harness: bench/run.sh, bench/servers.sh, bench/valid_cells.py, win/run.ps1, win/run-order.ps1 (the repo
#     copies bench/sync.sh made at the plumbing tests; checked equal to the workspace here);
#   - bench/make_order_e4e5.py and runs/order-e4e5.txt, checked here: the script, run on the committed data/raw,
#     must reproduce the order file byte for byte;
#   - analysis/e1.py, e2.py, e3.py (skip knob runs), checked here: their outputs on the committed data must equal
#     data/derived byte for byte;
#   - diag/test-e4e5.ps1 and diag/check-e4e5-test.py (the plumbing tests of 2026-12-07), this script,
#     env/env-20261207-driver-621.47.json and docs/step0-log.md.
# Stops if HEAD isn't 7e4ce04, the tree holds anything but the expected v1.3 changes, data/raw has changes or any
# knob run, or a check fails. Adds files by explicit path. Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_*.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e4e5-prereg.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
PY="$R/.venv-vllm/bin/python"
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in 7e4ce04*) ;; *) echo "HEAD is not the E0 outputs commit 7e4ce04; stopping"; exit 4;; esac
git rev-parse -q --verify refs/tags/protocol-v1.3 > /dev/null && { echo "tag protocol-v1.3 exists; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
st="$(git status --porcelain --untracked-files=all | sort | tr '\n' '|')"
want=" M bench/run.sh| M bench/servers.sh| M bench/valid_cells.py| M win/run-order.ps1| M win/run.ps1|?? bench/make_order_e4e5.py|"
[ "$st" = "$want" ] || { echo "unexpected repo state: $st; stopping"; exit 7; }
[ -z "$(git status --porcelain -- data/raw)" ] || { echo "data/raw has changes; stopping"; exit 8; }
! ls data/raw | grep -q -- '-E[45]-' || { echo "data/raw holds a knob run: E4/E5 data before pre-registration; stopping"; exit 8; }
grep -q '^\*\*Status: v1.3, 2026-12-06\*\*' "$W/PROTOCOL.md" || { echo "GPU\\PROTOCOL.md is not v1.3; stopping"; exit 8; }

# the harness: copy from the workspace (bench/sync.sh's mirror), then the default command must still be v1.2's
cp -p "$W/bench/run.sh" "$W/bench/servers.sh" "$W/bench/valid_cells.py" "$W/bench/make_order_e4e5.py" bench/
cp -p "$W/run.ps1" win/run.ps1
cp -p "$W/run-order.ps1" win/run-order.ps1
t="$(mktemp -d)"; trap 'rm -rf "$t"' EXIT
git show HEAD:bench/servers.sh > "$t/servers-head.sh"
cmds() { ( unset SERVER_EXTRA; source "$1"; server_cmd "$2" "$3" 8000 ${4:+"$4"}; printf '%s\n' "${CMD[@]}" ); }
for s in vllm sglang; do for m in M1 M2; do
  [ "$(cmds "$t/servers-head.sh" $s $m)" = "$(cmds bench/servers.sh $s $m)" ] \
    && [ "$(cmds "$t/servers-head.sh" $s $m)" = "$(cmds bench/servers.sh $s $m default)" ] \
    || { echo "default command for $s $m differs from v1.2; stopping"; exit 9; }
done; done
echo "== default commands = v1.2's on all 4 stack x model pairs"

# the order must be what the generator gives on the committed data/raw
python3 bench/make_order_e4e5.py > "$t/order.txt"
cmp -s "$t/order.txt" "$W/runs/order-e4e5.txt" || { echo "make_order_e4e5.py does not reproduce GPU\\runs\\order-e4e5.txt; stopping"; diff "$t/order.txt" "$W/runs/order-e4e5.txt" | head; exit 10; }
echo "== make_order_e4e5.py reproduces runs/order-e4e5.txt ($(grep -vc '^#' "$t/order.txt") run lines; sha256 $(sha256sum < "$t/order.txt" | cut -c1-16))"
python3 bench/make_order_e4e5.py --contingent | grep -q '^# VALID in r1: none, so no runs$' || { echo "--contingent lists runs before any E4 data; stopping"; exit 10; }

# analysis guards: E1-E3 outputs on the committed data must not change
cp -p "$W/analysis/e1.py" "$W/analysis/e2.py" "$W/analysis/e3.py" analysis/
cp -a data/derived "$t/derived"
(cd analysis && for f in e1 e2 e3; do DERIVED_DIR="$t/derived" "$PY" -B $f.py | tail -1; done)
for f in $(cd data/derived && ls e1* e2* e3*); do
  cmp -s "data/derived/$f" "$t/derived/$f" || { echo "analysis output $f changed; stopping"; exit 11; }
done
echo "== e1/e2/e3 outputs unchanged"

mkdir -p runs diag env docs
cp -p "$W/PROTOCOL.md" PROTOCOL.md
cp -p "$W/runs/order-e4e5.txt" runs/order-e4e5.txt
cp -p "$W/diag/test-e4e5.ps1" "$W/diag/check-e4e5-test.py" "$W/diag/commit-e4e5-prereg.sh" diag/
cp -p "$W/env/env-20261207-driver-621.47.json" env/
cp -p "$W/step0-log.md" docs/step0-log.md
python3 - <<'EOF'
import pathlib
p = pathlib.Path("README.md"); s = p.read_text()
old = ("**Status: measurement protocol v1.2** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2\n"
       "only how E1's roofline counts weight bytes; see `PROTOCOL.md` section 13).")
new = ("**Status: measurement protocol v1.3** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2\n"
       "only how E1's roofline counts weight bytes, v1.3 fixes E4's and E5's knobs, order and analysis rules before their\n"
       "data and records the environment changes found on 2026-12-07; see `PROTOCOL.md` section 13).")
assert s.count(old) == 1, "README status line not found"
p.write_text(s.replace(old, new))
EOF

git add -- PROTOCOL.md README.md bench/run.sh bench/servers.sh bench/valid_cells.py bench/make_order_e4e5.py \
  win/run.ps1 win/run-order.ps1 analysis/e1.py analysis/e2.py analysis/e3.py runs/order-e4e5.txt \
  diag/test-e4e5.ps1 diag/check-e4e5-test.py diag/commit-e4e5-prereg.sh env/env-20261207-driver-621.47.json \
  docs/step0-log.md
echo "== staged"; git diff --cached --stat
[ -z "$(git status --porcelain --untracked-files=all | grep -v '^[AM] ')" ] || { echo "something left unstaged:"; git status --short; exit 12; }
git commit -q -F - <<'EOF'
PROTOCOL v1.3: pre-register E4 (server knobs) and E5 (prefix caching)

E4 and E5 are fixed here, before any of their data exists (PROTOCOL section 13, v1.3).

Knobs change one setting at a time from the frozen command (bench/servers.sh, server_cmd's fourth
argument). "default" gives exactly v1.2's command, checked on all four stack x model pairs.
- kv-4224: KV cache 4,224 tokens, about N/2 (replaces v1's memory fraction)
- maxseqs-15: at most 15 running sequences
- chunk-1024, chunk-4096: half and double the 2,048-token prefill budget
- graphs-8 (vLLM) and graphs-64 (SGLang): CUDA-graph max batch
- attn-flashinfer (vLLM): the same-attention-backend control
- fp8-kv: e4m3 KV cache at the same N tokens
- prefix-off (E5)

E4 runs M2 x W1 and E5 runs M2 x W4, closed loop c = 1..64, with a default re-run in the same sessions
and 3 repeats. The analysis rules are fixed too: baseline, further comparisons, KV-limited points,
knob evidence, the failure rule, and separation from E1-E3.

runs/order-e4e5.txt (bench/make_order_e4e5.py) has 49 runs, about 12.6-16.2 h. Four (knob, stack)
pairs spilled (condition 7) in their plumbing test: vLLM attn-flashinfer and fp8-kv, SGLang
chunk-4096 and graphs-64. By the user's decision they get one formal repeat, in r1 only. A pair
whose r1 run is VALID gets its r2 and r3 after the main order (make_order_e4e5.py --contingent).

Plumbing tests (diag/test-e4e5.ps1: M2, c = 64, 128 requests, data/test; checked by
diag/check-e4e5-test.py). These are -Test runs, so no timing from them is a result.
- 13 of the 17 cells pass every check: the setting is in effect, the KV tokens are the knob's, the
  run is VALID, and every request is exact.
- The other 4 fail condition 7 only.
- vLLM refused the planned kv-half (3,968 tokens, less than one 4,096-token request); the user chose
  4,224 tokens.
- One log pattern was corrected (vLLM 0.34.0's FlashInfer backend line).

Environment changes found on 2026-12-07, now recorded:
- NVIDIA driver 592.00 -> 621.47, kept by the user's decision; bench/run.sh refuses any other driver.
- Windows build 26200 -> 26300.
- WSL .wslconfig: memory 6 GB, swap 8 GB.
From v1.3, run.json and win.json record the driver, host RAM and swap, the Windows build and
.wslconfig with every run (env/env-20261207-driver-621.47.json).

Harness:
- run.ps1 takes -Experiment/-Knob.
- run-order.ps1 and valid_cells.py carry the order line's sixth field in the resume key.
- analysis/e1.py, e2.py and e3.py skip knob runs. Their outputs on the committed data are unchanged;
  this commit's script checks that.
EOF
git tag protocol-v1.3
echo "== committed $(git rev-parse --short HEAD), tagged protocol-v1.3"; git log --oneline -n 3; git status --short || true
