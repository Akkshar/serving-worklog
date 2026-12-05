#!/usr/bin/env bash
# Commit PROTOCOL v1.1 and the post-freeze tooling to the LOCAL ~/serving-worklog repo (approved 2026-12-05:
# local commits and tag, no push, no attribution lines). There is no remote. Two commits:
#   1. post-freeze run tooling (rest step, ASUS snapshots, order helpers, P0-latch / gate diagnostics);
#   2. PROTOCOL v1.1 (client pool keepalive_timeout=2.0) with its tests, tagged protocol-v1.1.
# Adds files by explicit path, so data/raw (untracked) is left alone. Git identity comes from GIT_AUTHOR_* /
# GIT_COMMITTER_* env vars, as in freeze-v1.sh, so no git config is changed.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -e env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-v1.1.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse protocol-v1)" ] || { echo "HEAD is not protocol-v1; stopping"; exit 4; }
git rev-parse -q --verify refs/tags/protocol-v1.1 >/dev/null && { echo "tag protocol-v1.1 exists; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }

bash "$W/bench/sync.sh"
case "$(sha256sum bench/client.py)" in a5656582fdba391e*) ;; *) echo "bench/client.py is not the tested v1.1 (a5656582...)"; exit 7;; esac
mkdir -p diag env docs
cp -p "$W/PROTOCOL.md" PROTOCOL.md
cp -p "$W/step0-log.md" docs/step0-log.md
cp -p "$W"/env/armoury-crate-2026-12-03.md "$W"/env/asus-settings-*.txt env/
cp -rp "$W/diag/." diag/
cat > README.md <<'EOF'
# Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop

**Status: measurement protocol v1.1** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, see
`PROTOCOL.md` section 13). E1 and E2 were measured with the v1 client. No results yet.

| Path | What |
|---|---|
| `PROTOCOL.md` | The measurement protocol: frozen at v1 before any result, then changed only by numbered versions (section 13) |
| `docs/step0-log.md` | Environment check and run log: every step-0 number in the protocol comes from here |
| `bench/` | Benchmark harness: shared client, one-run script, frozen server flags, validity checker, native-client cross-check, order helpers |
| `win/` | Windows-side scripts (run wrapper, order runner with rest step, GPU memory logger, spill probes, ASUS settings snapshot) |
| `env/` | Frozen environment: `env.json`, package lists, help dumps, Armoury Crate / ASUS settings snapshots |
| `diag/` | Diagnostics: the v1.1 keep-alive investigation and its tests, cooldown-gate and P-state checks |
| `step0/`, `logs/` | Step-0 scripts and their logs |
| `data/raw/` | Benchmark runs (after v1 only). Never edited |
EOF

git add win/run-order.ps1 win/asus-settings.ps1 bench/sync.sh bench/make_order.py bench/valid_cells.py \
  env/armoury-crate-2026-12-03.md env/asus-settings-*.txt \
  diag/asus-reg.ps1 diag/dgpu-holders.ps1 diag/dia-test.ps1 diag/gate-history.sh diag/gate-mimic.sh diag/gate10.sh \
  diag/long-gap-poll.ps1 diag/points-check.sh diag/pstate-history.sh diag/rest-test.ps1 diag/sparse-poll.sh
echo "== commit 1 staged"; git diff --cached --stat
git commit -q -F - <<'EOF'
Add post-freeze run tooling

Tools added while running E1 and E2 under PROTOCOL v1. None changes a
measurement, a bench file's behaviour or the frozen cooldown gate.

- win/run-order.ps1 runs a pre-registered order file through run.ps1,
  resumes after an interruption, re-runs an INVALID run once, and
  rests the GPU (one read every 30 s until <= 47 C) before each run.
- bench/make_order.py writes the E1+E2 order; bench/valid_cells.py
  lists cells that already have a VALID run. bench/sync.sh also
  mirrors the two new Windows scripts.
- win/asus-settings.ps1 snapshots the ASUS / Armoury Crate registry
  settings; env/ holds the snapshots before and after E1+E2 and the
  Armoury Crate settings used.
- diag/ holds the read-only checks behind the P0-latch and
  cooldown-gate notes in docs/step0-log.md, and points-check.sh,
  which recomputes every VALID run's points from requests.jsonl.
EOF

git add bench/client.py PROTOCOL.md docs/step0-log.md README.md \
  diag/keepalive diag/keepalive-evidence.sh diag/failed-reqs.sh diag/retry-test-v11.ps1 diag/commit-v1.1.sh
echo "== commit 2 staged"; git diff --cached --stat
git commit -q -F - <<'EOF'
PROTOCOL v1.1: expire pooled client connections after 2 s idle

Two E1+E2 runs (vLLM M1 W2 r1 and r3) each lost one request to
ServerDisconnectedError. Both servers close an idle keep-alive
connection after 5 s, while aiohttp kept pooled connections for 15 s
and hands out the oldest first, so a request could get a connection
the server was closing. bench/client.py now builds its session with
TCPConnector(limit=0, keepalive_timeout=2.0) and writes
client_version "v1.1" to summary.json.

Checked on a stand-in server (race: v1 failed 2 of 42, v1.1 0 of 42)
and once on real vLLM (M1 W2 -Test, 2026-12-05: VALID on all 7
conditions, 0 errors in 800 requests, every point inside the range of
the v1 runs). E1 and E2 stay v1 data; E3 onwards uses v1.1. Details
in PROTOCOL.md section 13 and diag/keepalive/.
EOF
git tag protocol-v1.1
echo "== log"; git log --oneline --decorate -n 3
echo "== tags"; git tag
echo "== left untracked or modified (outside data/)"; git status --short | grep -v ' data/' || echo "(none)"
echo "== untracked data/raw run dirs"; git status --short --untracked-files=all | grep ' data/raw/' | cut -d/ -f1-3 | sort -u | wc -l
