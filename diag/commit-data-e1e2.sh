#!/usr/bin/env bash
# Commit the E1+E2 raw data and its pre-registered run order to the LOCAL ~/serving-worklog repo (approved
# 2026-12-05: local commit, no push, no attribution lines). data/raw is added exactly as written; nothing in it is
# edited, moved or deleted. Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars, as in freeze-v1.sh.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -e env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-data-e1e2.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse protocol-v1.1)" ] || { echo "HEAD is not protocol-v1.1; stopping"; exit 4; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
[ -z "$(git ls-files data)" ] || { echo "data/ already has tracked files; stopping"; exit 7; }
n=$(find data/raw -mindepth 1 -maxdepth 1 -type d | wc -l)
[ "$n" = 44 ] || { echo "expected 44 run folders in data/raw, found $n; stopping"; exit 8; }

mkdir -p runs
cp -p "$W/runs/order-e1e2.txt" runs/order-e1e2.txt
cp -p "$W/diag/commit-data-e1e2.sh" diag/commit-data-e1e2.sh
git add data/raw runs/order-e1e2.txt diag/commit-data-e1e2.sh
echo "== staged"; git diff --cached --stat | tail -3
git commit -q -F - <<'EOF'
Add E1 and E2 raw data and their run order

runs/order-e1e2.txt is the pre-registered order, written by
bench/make_order.py a minute after the v1 freeze. data/raw holds every
run folder that order produced, unedited, all with the v1 client:

- 36 VALID runs, one for each of the 36 cells (E1: M1 and M2 x W3 at
  c=1; E2: M1 and M2 x W1 and W2 at c=1..64; both stacks, 3 repeats);
- 4 INVALID runs, kept as the protocol requires: 2 failed condition 2
  (the Steam client was on the dGPU) and 2 lost one request each to
  the keep-alive race fixed in v1.1;
- 4 folders from runs stopped at the cooldown gate, with nothing
  measured, holding only the Windows-side logs.
EOF
echo "== log"; git log --oneline --decorate -n 4
echo "== tracked data files"; git ls-files data | wc -l
echo "== left (outside data/test)"; git status --short | grep -v ' data/test' || echo "(none)"
