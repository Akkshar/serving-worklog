#!/usr/bin/env bash
# Commit PROTOCOL v1.2 and analysis v0 to the LOCAL ~/serving-worklog repo (approved 2026-12-05: local commits and
# tag, no push, no attribution lines). There is no remote. Two commits:
#   1. PROTOCOL v1.2 (E1 roofline counts the weight bytes a decode step reads) with the analysis scripts that apply it,
#      README, docs/step0-log.md and env/freeze-analysis.txt; tagged protocol-v1.2;
#   2. the outputs: data/derived and docs/img, rebuilt by analysis/run.sh at that tag on a clean tree, so
#      data/derived/MANIFEST.json records the tagged commit and no uncommitted change.
# Adds files by explicit path; data/raw is not touched (run.sh checks it). Git identity comes from GIT_AUTHOR_* /
# GIT_COMMITTER_* env vars, as in freeze-v1.sh, so no git config is changed.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -e env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-v1.2.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in 51a82c6*) ;; *) echo "HEAD is not the E1+E2 data commit 51a82c6; stopping"; exit 4;; esac
git rev-parse -q --verify refs/tags/protocol-v1.2 >/dev/null && { echo "tag protocol-v1.2 exists; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
git diff --quiet || { echo "tracked files modified; stopping"; git diff --stat; exit 7; }
grep -q '^\*\*Status: v1.2, 2026-12-05\*\*' "$W/PROTOCOL.md" || { echo "GPU\\PROTOCOL.md is not v1.2; stopping"; exit 8; }

# ---- commit 1: PROTOCOL v1.2 + analysis code
mkdir -p analysis docs env diag
cp -p "$W/PROTOCOL.md" PROTOCOL.md
cp -p "$W/step0-log.md" docs/step0-log.md
cp -p "$W"/analysis/*.py "$W"/analysis/*.sh analysis/
cp -p "$W/diag/commit-v1.2.sh" diag/commit-v1.2.sh
[ -s env/freeze-analysis.txt ] || { echo "env/freeze-analysis.txt missing (run analysis/make-venv.sh); stopping"; exit 9; }
cat > README.md <<'EOF'
# Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop

**Status: measurement protocol v1.2** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2
only how E1's roofline counts weight bytes; see `PROTOCOL.md` section 13). E1 and E2 were measured with the v1
client. Analysis v0: tables in `data/derived/` and charts in `docs/img/`, rebuilt from `data/raw` by
`analysis/run.sh`.

| Path | What |
|---|---|
| `PROTOCOL.md` | The measurement protocol: frozen at v1 before any result, then changed only by numbered versions (section 13) |
| `docs/step0-log.md` | Environment check and run log: every step-0 number in the protocol comes from here |
| `bench/` | Benchmark harness: shared client, one-run script, frozen server flags, validity checker, native-client cross-check, order helpers |
| `win/` | Windows-side scripts (run wrapper, order runner with rest step, GPU memory logger, spill probes, ASUS settings snapshot) |
| `env/` | Frozen environment: `env.json`, package lists, help dumps, Armoury Crate / ASUS settings snapshots, analysis venv freeze |
| `diag/` | Diagnostics: the v1.1 keep-alive investigation and its tests, cooldown-gate and P-state checks, commit scripts |
| `step0/`, `logs/` | Step-0 scripts and their logs |
| `runs/` | Pre-registered run orders |
| `data/raw/` | Benchmark runs (after v1 only). Never edited |
| `analysis/` | Scripts that build `data/derived/` and `docs/img/` from `data/raw/` (`run.sh` runs them all) |
| `data/derived/` | Tables per point, run and cell, `e1.md` / `e2.md` summaries, and `MANIFEST.json` (commit and hashes) |
| `docs/img/` | Charts, drawn from `data/derived/` only |
EOF
git add PROTOCOL.md README.md docs/step0-log.md env/freeze-analysis.txt diag/commit-v1.2.sh \
  analysis/common.py analysis/weights.py analysis/collect.py analysis/e1.py analysis/e2.py \
  analysis/plotstyle.py analysis/plot_e1.py analysis/plot_e2.py analysis/run.sh analysis/make-venv.sh
echo "== commit 1 staged"; git diff --cached --stat | tail -20
git commit -q -F - <<'EOF'
PROTOCOL v1.2: E1's roofline counts the weight bytes a decode step reads

v1 counted every tensor on disk as read per decode step. That counts
Qwen3-1.7B's tied embedding twice (it is stored twice, 0.622 GB each)
and all of Qwen2.5-7B-AWQ's untied input-embedding table (1.090 GB), of
which a decode step reads one row, and it put M1 at 99-103 % of the
ceiling. v1.2 counts every weight tensor except the input-embedding
table, the LM head once, and the KV cache at the current context.

This was found after seeing E1 data (PROTOCOL section 13 says so). It
scales both stacks of a model by the same factor, so no comparison
changes; v1's figure stays in e1.md for reference. The 358 GB/s
ceiling, the harness and the cooldown gate are unchanged, and nothing
needs re-running.

Also adds analysis v0, which builds data/derived and docs/img from
data/raw without writing to it:
- analysis/weights.py, collect.py, e1.py, e2.py write the tables
  (numpy only; run with the frozen .venv-vllm);
- analysis/plot_e1.py, plot_e2.py and plotstyle.py draw the charts
  (matplotlib 3.11.2 in .venv-analysis from make-venv.sh; freeze in
  env/freeze-analysis.txt);
- analysis/run.sh runs them all, stops if data/raw changes, and writes
  data/derived/MANIFEST.json.
README and docs/step0-log.md are brought up to date.
EOF
git tag protocol-v1.2
echo "== tagged"; git log --oneline --decorate -n 1

# ---- commit 2: outputs, rebuilt at the tag on a clean tree
bash "$W/analysis/run.sh"
git diff --quiet || { echo "run.sh changed a tracked file; stopping before commit 2"; git diff --stat; exit 10; }
"$R/.venv-analysis/bin/python" - <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
ok = m["repo_head"] == head and m["repo_dirty_outside_derived"] == [] and len(m["images"]) == 5
print("manifest:", m["repo_head"][:7], "dirty:", m["repo_dirty_outside_derived"], "images:", len(m["images"]))
sys.exit(0 if ok else 11)
PY
git add data/derived docs/img
echo "== commit 2 staged"; git diff --cached --stat | tail -20
git commit -q -F - <<'EOF'
Add analysis v0 outputs for E1 and E2

Built by analysis/run.sh at protocol-v1.2 on a clean tree from the 36
VALID runs in data/raw (runs.csv lists all 44 folders).
data/derived/MANIFEST.json records the commit and every script, table
and image hash.
- data/derived: tables per point, run and cell; e1.md and e2.md;
- docs/img: e1-decode, e1-thermal, e2-throughput,
  e2-tpot-vs-throughput and e2-ttft.

E1: batch-1 decode runs at 84-87 % (M1) and 73-76 % (M2) of the v1.2
ceiling, with no clear vLLM-SGLang difference. Within a run, decode
drops 5-6 % (M1) and 17-20 % (M2) as SW thermal slowdown lowers the SM
clock while the GPU stays at 85-87 C.
E2 (PROTOCOL section 8 rule, 28 points per metric): no clear difference
at 25 points for output tok/s, 19 for TPOT p50 and 20 for TTFT p50.
EOF
echo "== log"; git log --oneline --decorate -n 4
echo "== left (outside data/test)"; git status --short | grep -v ' data/test' || echo "(none)"
