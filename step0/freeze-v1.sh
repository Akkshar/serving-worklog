#!/usr/bin/env bash
# Freeze PROTOCOL v1 into the LOCAL ~/serving-worklog git repo (approved 2026-12-03: local commit, no push).
# Copies the protocol, step-0 log, step-0 scripts and Windows-side step-0 logs into the repo, snapshots the
# environment (bench/env_snapshot.py -> env/env.json), writes FROZEN-v1 (from now on run.ps1 sends runs without
# -Test to data/raw), commits, and tags protocol-v1. Never pushes; there is no remote.
# Git identity comes from GIT_AUTHOR_*/GIT_COMMITTER_* env vars (run.ps1-style caller passes the user's own
# Windows git identity), so no git config is changed.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/freeze-v1.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
cd "$R"
[ -e FROZEN-v1 ] && { echo "already frozen: $(cat FROZEN-v1)"; exit 1; }
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
bash "$W/bench/sync.sh"
mkdir -p docs step0 logs/step0-win
cp -p "$W/PROTOCOL.md" PROTOCOL.md
cp -p "$W/step0-log.md" docs/step0-log.md
cp -p "$W"/{setup-step0.sh,smoke-step0.sh,fix-nvcc-13.0.sh,make-cuda-shim.sh,download-model.sh,download-m2.sh,idle-check.sh,serve-check.sh,vram-probe.py,vram-ramp.py,freeze-v1.sh} step0/
cp -p "$W"/logs-step0/* logs/step0-win/
python3 bench/env_snapshot.py env/env.json
cat > .gitignore <<'EOF'
.venv-*/
toolchain/
data/test/
__pycache__/
*.pyc
EOF
cat > README.md <<'EOF'
# Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop

**Status: measurement protocol v1 frozen. No results yet.**

| Path | What |
|---|---|
| `PROTOCOL.md` | The measurement protocol, frozen at v1 before any result |
| `docs/step0-log.md` | Environment check: every step-0 number in the protocol comes from here |
| `bench/` | Benchmark harness: shared client, one-run script, frozen server flags, validity checker, native-client cross-check |
| `win/` | Windows-side scripts (run wrapper, GPU memory logger, spill probes) |
| `env/` | Frozen environment: `env.json`, package lists, help dumps |
| `step0/`, `logs/` | Step-0 scripts and their logs |
| `data/raw/` | Benchmark runs (after v1 only). Never edited |
EOF
echo "PROTOCOL v1 frozen $(date -u +%FT%TZ). From now on, runs without -Test go to data/raw/." > FROZEN-v1
git add -A
git commit -q -F - <<'EOF'
Freeze measurement protocol v1

Step 0 complete: vLLM 0.34.0 and SGLang 1.0.0 serve M1 (Qwen3-1.7B) and
M2 (Qwen2.5-7B-Instruct-AWQ) on the RTX 3070 Ti Laptop under WSL2 in
Standard GPU mode, at a fixed KV size per model (M1 11,520 tokens,
M2 7,936), without spilling past the measured 7,867 MiB dedicated-memory
ceiling. Adds the benchmark harness (bench/, win/), the environment
snapshot, the step-0 scripts and logs, and the FROZEN-v1 marker.
EOF
git tag protocol-v1
git log --stat -1 | head -80
git status --short | head
