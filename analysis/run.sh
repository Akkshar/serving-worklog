#!/usr/bin/env bash
# #7 serving worklog: rebuild data/derived from data/raw (and data/e0). CPU only; never writes under data/raw or data/e0.
# Runs the table steps with the frozen vLLM venv's Python (numpy only) and the plot steps with .venv-analysis
# (make-venv.sh), and writes data/derived/MANIFEST.json (repo commit, script / output / image hashes, numpy and
# matplotlib versions). The repo is ~/serving-worklog. Two ways to run it (2026-12-10: no paths are written in):
#   - in a clone: bash ~/serving-worklog/analysis/run.sh. It uses the repo's own analysis/ and writes nowhere else;
#   - the author's way: bash <workspace>/analysis/run.sh, from the Windows folder where the scripts are edited. It
#     first mirrors that folder's analysis/*.py and *.sh into the repo (as bench/sync.sh does for bench/), and
#     afterwards copies the .md summaries and docs/img charts to <workspace>/analysis/out for reading on Windows.
set -euo pipefail
R="$HOME/serving-worklog"
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"   # the folder above this script's analysis/
W=""; [ "$SELF" = "$(cd "$R" && pwd -P)" ] || W="$SELF"   # empty when run from the repo itself
if [ -n "$W" ] && [ -e "$W/.git" ]; then
  echo "run.sh: $W is a git clone, not ~/serving-worklog; the scripts, venvs and models expect the repo there"; exit 2
fi
PY="$R/.venv-vllm/bin/python"
mkdir -p "$R/analysis" "$R/data/derived"
if [ -n "$W" ]; then mkdir -p "$W/analysis/out"; cp -p "$W"/analysis/*.py "$W"/analysis/*.sh "$R/analysis/"; fi
cd "$R/analysis"
raw_before=$(cd "$R" && find data/raw $([ -d "$R/data/e0" ] && echo data/e0) -type f -printf '%P %s %T@\n' | sort | sha256sum)
"$PY" weights.py
"$PY" collect.py
"$PY" e1.py
"$PY" e2.py
"$PY" e3.py  # exits 1 (and stops this script) until all 24 runs of runs/order-e3.txt are VALID
if [ -d "$R/data/e0" ]; then "$PY" e0.py; fi  # E0 sanity, once data/e0 exists (reads data/e0 and the ~/models tokenizers)
# E4 and E5 (PROTOCOL v1.3), once any of their runs is in data/raw; like e3.py, each exits 1 (and stops this script)
# while runs of the pre-registered order are still due
E4=no; E5=no
if ls -d "$R"/data/raw/*-E4-* >/dev/null 2>&1; then E4=yes; "$PY" e4.py; fi
if ls -d "$R"/data/raw/*-E5-* >/dev/null 2>&1; then E5=yes; "$PY" e5.py; fi
# E6 (PROTOCOL v1.5), once any of its runs is in data/raw: tables only (e6-steps.csv, e6-shares.csv, e6-kernels.csv,
# e6.md), from each run's gpu.csv.gz and nvtx.csv.gz; it reads data/derived/e4.csv for context, so it runs after e4.py
if ls -d "$R"/data/raw/*-E6-* >/dev/null 2>&1; then "$PY" e6.py; fi
# E7 (PROTOCOL v1.6), once any of its runs is in data/raw: tables only (e7-attempts.csv, e7-configs.csv,
# e7-points.csv, e7.md). It reads the committed step-0 logs under logs/ and ~/models/Qwen3-8B-AWQ's safetensors headers
if ls -d "$R"/data/raw/*-E7-* >/dev/null 2>&1; then "$PY" e7.py; fi
PA="$R/.venv-analysis/bin/python"  # matplotlib 3.11.2 + numpy 2.3.5 (make-venv.sh); plots read data/derived only
"$PA" plot_e1.py
"$PA" plot_e2.py
"$PA" plot_e3.py
if [ "$E4" = yes ]; then "$PA" plot_e4.py; fi
if [ "$E5" = yes ]; then "$PA" plot_e5.py; fi
raw_after=$(cd "$R" && find data/raw $([ -d "$R/data/e0" ] && echo data/e0) -type f -printf '%P %s %T@\n' | sort | sha256sum)
[ "$raw_before" = "$raw_after" ] || { echo "data/raw or data/e0 changed during analysis; this must never happen"; exit 9; }
"$PA" - <<'EOF'
import hashlib, json, pathlib, subprocess, numpy, matplotlib, datetime
R = pathlib.Path.home() / "serving-worklog"
sh = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
m = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "repo_head": subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "repo_dirty_outside_derived": subprocess.run(["git", "-C", str(R), "status", "--porcelain", "--", ".",
        ":!data/derived", ":!data/test", ":!analysis", ":!docs/img"], capture_output=True, text=True).stdout.splitlines(),
    "numpy": numpy.__version__,
    "matplotlib": matplotlib.__version__,
    "images": {p.name: sh(p) for p in sorted((R / "docs/img").glob("*.png"))},
    "scripts": {p.name: sh(p) for p in sorted((R / "analysis").glob("*")) if p.suffix in (".py", ".sh")},
    "bench_points_py": sh(R / "bench/points.py"),
    "outputs": {p.name: sh(p) for p in sorted((R / "data/derived").glob("*")) if p.name != "MANIFEST.json"},
}
(R / "data/derived/MANIFEST.json").write_text(json.dumps(m, indent=1) + "\n")
print("manifest:", m["repo_head"][:7], "numpy", m["numpy"], len(m["outputs"]), "outputs")
EOF
if [ -n "$W" ]; then
  cp -p "$R"/data/derived/*.md "$R"/docs/img/*.png "$W/analysis/out/"
  echo "summaries and charts copied to GPU\\analysis\\out"
fi
