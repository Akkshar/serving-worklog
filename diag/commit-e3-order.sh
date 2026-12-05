#!/usr/bin/env bash
# Commit the pre-registered E3 order and its tooling to the LOCAL ~/serving-worklog repo (approved 2026-12-05: local
# commit, no push, no tag, no attribution lines). There is no remote. One commit, before any E3 data exists:
#   - bench/make_order_e3.py (the rate rule) and runs/order-e3.txt (its output), checked here: the script, run on the
#     committed data/derived/e2.csv, must reproduce the order file byte for byte;
#   - bench/valid_cells.py and win/run-order.ps1 (run-order.ps1 takes "rate:" lists; the resume key gains the pattern);
#   - diag/test-e3-openloop.ps1 and diag/check-e3-test.py (the open-loop -Test runs of 2026-12-05, both VALID);
#   - docs/step0-log.md and this script.
# Adds files by explicit path; data/raw is not touched. Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -e env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e3-order.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in 915cb2c*) ;; *) echo "HEAD is not the analysis-outputs commit 915cb2c; stopping"; exit 4;; esac
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
mod="$(git diff --name-only | sort | tr '\n' ' ')"
[ "$mod" = "bench/valid_cells.py win/run-order.ps1 " ] || { echo "unexpected modified files: $mod; stopping"; exit 7; }
[ -z "$(git status --porcelain -- data/raw)" ] || { echo "data/raw has changes; stopping"; exit 8; }

# the repo copies (mirrored by bench/sync.sh) must be the workspace files
for f in bench/make_order_e3.py bench/valid_cells.py; do cmp -s "$W/$f" "$f" || { echo "$f differs from workspace; stopping"; exit 9; }; done
cmp -s "$W/run-order.ps1" win/run-order.ps1 || { echo "win/run-order.ps1 differs from workspace; stopping"; exit 9; }

# the order must be what the rule gives on the committed E2 table
git diff --quiet HEAD -- data/derived/e2.csv || { echo "data/derived/e2.csv differs from HEAD; stopping"; exit 10; }
tmp="$(mktemp)"; trap 'rm -f "$tmp"' EXIT
python3 bench/make_order_e3.py > "$tmp"
cmp -s "$tmp" "$W/runs/order-e3.txt" || { echo "make_order_e3.py does not reproduce GPU\\runs\\order-e3.txt; stopping"; diff "$tmp" "$W/runs/order-e3.txt" | head; exit 11; }
echo "== make_order_e3.py reproduces runs/order-e3.txt ($(grep -vc '^#' "$tmp") run lines)"

mkdir -p runs diag docs
cp -p "$W/runs/order-e3.txt" runs/order-e3.txt
cp -p "$W/diag/test-e3-openloop.ps1" diag/test-e3-openloop.ps1
cp -p "$W/diag/check-e3-test.py" diag/check-e3-test.py
cp -p "$W/diag/commit-e3-order.sh" diag/commit-e3-order.sh
cp -p "$W/step0-log.md" docs/step0-log.md
git add bench/make_order_e3.py bench/valid_cells.py win/run-order.ps1 runs/order-e3.txt \
  diag/test-e3-openloop.ps1 diag/check-e3-test.py diag/commit-e3-order.sh docs/step0-log.md
echo "== staged"; git diff --cached --stat
git commit -q -F - <<'EOF'
Pre-register E3: open-loop rates picked from E2, and the run order

E3's rates are fixed before any E3 data exists, by one rule for every (model, workload), applied to the committed
E2 medians (data/derived/e2.csv at protocol-v1.2) by bench/make_order_e3.py:
- G* = the best E2 goodput and X* = the best E2 request throughput, each over every c and both stacks;
- 6 rates spaced geometrically from 0.5 G* to 1.1 X*, rounded to 2 significant figures; both stacks get the
  same rates. 200 requests per rate, arrival seed 0.

  M1 W1: 1.7 2.1 2.5 3 3.7 4.4 req/s
  M1 W2: 0.65 0.78 0.93 1.1 1.3 1.6
  M2 W1: 0.4 0.55 0.76 1 1.4 2
  M2 W2: 0.2 0.25 0.3 0.37 0.45 0.54

runs/order-e3.txt: 3 repeats, repeat-major, 24 runs, about 12 h of measured time. Stack order is reversed in r2,
and rates descend in r2.

Runner: run-order.ps1 sends a "rate:" list as run.ps1 -Rate. valid_cells.py adds the sweep pattern (c or rate)
to the resume key, so E2's VALID runs don't mark E3 cells as done.

Checked before E3: diag/test-e3-openloop.ps1 ran one open-loop -Test run per stack (M1 W1, 0.25 and 4.4 req/s,
40 requests, data/test). Both were VALID with 0 errors. The client kept to the seeded schedule (worst lateness
11.2 ms), and both stacks got the same arrivals (to within 2.4 ms), as diag/check-e3-test.py reports.

A fixed seed's realised rate differs from the nominal one: by -9 % to +18 % over 200 requests (docs/step0-log.md
has the table). The E3 analysis will report goodput against the realised rate, with the nominal rate as the label.
EOF
echo "== committed"; git log --oneline -3; git status --short
