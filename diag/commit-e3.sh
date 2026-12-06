#!/usr/bin/env bash
# Commit E3 to the LOCAL ~/serving-worklog repo (approved 2026-12-06: "Yes, commit"; local commits only, no push, no
# tag, no attribution lines). There is no remote. Three commits, stopping at the first surprise:
#   1. data/raw: every folder runs/order-e3.txt produced, unedited: 24 VALID runs and 3 cooldown-gate refusals. The
#      gate attempt cut short by the 23:44 bugcheck left an empty folder, which git can't track; it stays on disk;
#   2. the E3 analysis code (analysis/e3.py, plot_e3.py and the load-pattern split in common, collect, e2, plotstyle
#      and run.sh) and the E3 tooling (diag/start-e3.ps1, diag/memtest-results.ps1, this script);
#   3. analysis/run.sh on the then clean tree, and its outputs (data/derived, docs/img) with docs/step0-log.md. The
#      E3 tables must come out byte-identical to the 2026-12-06 16:55 preview the commit message quotes, and the E1
#      and E2 outputs identical to HEAD.
# Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -e env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e3.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in eddd90f*) ;; *) echo "HEAD is not the E3 pre-registration commit eddd90f; stopping"; exit 4;; esac
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }

# --- what is changed must be exactly what this script expects
code_mod="analysis/collect.py analysis/common.py analysis/e2.py analysis/plotstyle.py analysis/run.sh"
code_new="analysis/e3.py analysis/plot_e3.py"
mod="$(git diff --name-only -- . ':!data/derived' | sort | tr '\n' ' ')"
[ "$mod" = "$code_mod " ] || { echo "unexpected modified files: $mod; stopping"; exit 7; }
new="$(git status --porcelain --untracked-files=all -- . ':!data/raw' ':!data/derived' ':!docs/img' | grep '^?? ' | cut -c4- | sort | tr '\n' ' ')"
[ "$new" = "$code_new " ] || { echo "unexpected untracked files: $new; stopping"; exit 7; }
git diff --quiet -- data/raw || { echo "a tracked data/raw file changed; stopping"; exit 8; }
for f in $code_mod $code_new analysis/*.py analysis/*.sh; do
  cmp -s "$W/$f" "$f" || { echo "$f differs from the workspace copy; stopping"; exit 9; }
done
[ "$(cd "$W/analysis" && ls *.py *.sh | sort)" = "$(cd analysis && ls *.py *.sh | sort)" ] || { echo "analysis file sets differ; stopping"; exit 9; }

# --- 1. E3 raw data
mapfile -t runs < <(git status --porcelain -- data/raw | sed -n 's|^?? data/raw/\([^/]*\)/$|\1|p' | sort)
[ "$(git status --porcelain -- data/raw | wc -l)" = "${#runs[@]}" ] || { echo "data/raw has changes other than new folders; stopping"; exit 8; }
[ "${#runs[@]}" = 27 ] || { echo "expected 27 new data/raw folders, found ${#runs[@]}; stopping"; exit 8; }
valid=0; stopped=0
for d in "${runs[@]}"; do
  case "$d" in 2026120[56]T*Z-*-M[12]-W[12]-r[123]) ;; *) echo "unexpected folder $d; stopping"; exit 8;; esac
  if [ -f "data/raw/$d/run.json" ]; then
    python3 -c 'import json, sys; r = json.load(open(sys.argv[1]))
sys.exit(0 if r["validity"]["valid"] and "--rate" in r.get("sweep_args", []) else 1)' "data/raw/$d/run.json" \
      || { echo "$d is not a VALID open-loop run; stopping"; exit 8; }
    valid=$((valid + 1))
  else
    [ "$(ls "data/raw/$d" | tr '\n' ' ')" = "win-gpu-mem.csv win.json " ] || { echo "$d: unexpected files; stopping"; exit 8; }
    stopped=$((stopped + 1))
  fi
done
[ "$valid" = 24 ] && [ "$stopped" = 3 ] || { echo "found $valid VALID and $stopped stopped, expected 24 and 3; stopping"; exit 8; }
empty=data/raw/20261205T180228Z-sglang-M1-W1-r1
[ -d "$empty" ] && [ -z "$(ls -A "$empty")" ] || { echo "$empty is not the expected empty folder; stopping"; exit 8; }
echo "== data/raw: 24 VALID open-loop runs, 3 gate refusals, 1 empty folder (untrackable)"

git add -- "${runs[@]/#/data/raw/}"
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Add E3 raw data: 24 VALID open-loop runs

data/raw gains every run folder that runs/order-e3.txt produced between 2026-12-05 22:01 and 2026-12-06 16:50
(IST), unedited, all with the v1.1 client:

- 24 VALID runs, one for each cell: M1 and M2 x W1 and W2, both stacks, 3 repeats. Each run offers 6 Poisson
  rates of 200 requests from arrival seed 0;
- 3 folders from runs stopped at the cooldown gate (22:44, 23:28 and 03:28), with nothing measured, holding only
  the Windows-side logs.

No run was INVALID. A fourth gate attempt (20261205T180228Z-sglang-M1-W1-r1, from 23:32) was cut short when
Windows bugchecked (0x116, nvlddmkm) at 23:44, with the GPU idle and no server started. Its folder is empty, so
git can't track it; it stays on disk, unedited. A second bugcheck (0x139) at 01:00 came while the launcher was
waiting to start. docs/step0-log.md has the details.
EOF
echo "== committed $(git rev-parse --short HEAD) (raw data)"

# --- 2. E3 analysis code and tooling
cp -p "$W/diag/start-e3.ps1" diag/start-e3.ps1
cp -p "$W/diag/memtest-results.ps1" diag/memtest-results.ps1
cp -p "$W/diag/commit-e3.sh" diag/commit-e3.sh
git add -- $code_mod $code_new diag/start-e3.ps1 diag/memtest-results.ps1 diag/commit-e3.sh
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
E3 analysis: goodput at the SLO over the open-loop sweep, and the E3 run tooling

analysis/ splits runs by load pattern, so E3's open-loop W1 and W2 runs don't feed E2:
- common.pattern() reads it from run.json (client --rate: open loop "rate", else closed loop "c"); rate_of()
  parses "rate=1.7" points, and conc() refuses them;
- common.open_loop_extras() adds per point the realised offered rate, (n - 1) / (last send - first send), the
  worst lateness against the seeded schedule, and the count of requests meeting both SLOs, which e3.py checks
  against points.py's goodput;
- collect.py writes the pattern and the nominal rate into points.csv and runs.csv; e2.py keeps closed-loop runs
  only, and its outputs are unchanged; ratio_txt() moves to common.py;
- e3.py: per (model, workload, stack, rate) the median of 3 [min-max] of every metric, the section 8 comparison
  per rate, and max goodput (each run's highest over its 6 rates, median of 3 per stack). It exits 1 until all
  24 runs of runs/order-e3.txt are VALID;
- plot_e3.py: goodput, TTFT p99 and TPOT p99 against the realised rate, 2 x 2 per model and workload;
- DERIVED_DIR and IMG_DIR let the scripts be tried without touching the committed outputs; run.sh never sets
  them, and now runs e3.py and plot_e3.py.

diag/start-e3.ps1 started E3 at a set time and called run-order.ps1 again after each cooldown-gate refusal (it
skips cells that have a VALID run); the gate and every bench file are unchanged. diag/memtest-results.ps1 reads
the Windows Memory Diagnostic result (no errors, 2026-12-06 17:38). diag/commit-e3.sh makes these commits.
EOF
echo "== committed $(git rev-parse --short HEAD) (analysis code and tooling)"

# --- 3. run.sh on the clean tree, then its outputs
e3_files="data/derived/e3.csv data/derived/e3-compare.csv data/derived/e3-max.csv data/derived/e3.md data/derived/points.csv data/derived/runs.csv"
before="$(sha256sum $e3_files)"
bash "$W/analysis/run.sh"
[ "$(sha256sum $e3_files)" = "$before" ] || { echo "E3 tables differ from the 16:55 preview; stopping before commit 3"; exit 10; }
python3 - <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if m["repo_head"] != head or m["repo_dirty_outside_derived"]:
    sys.exit(f"MANIFEST: head {m['repo_head'][:7]} (HEAD {head[:7]}), dirty {m['repo_dirty_outside_derived']}; stopping")
print("== MANIFEST: clean tree at", head[:7])
PY
git diff --quiet HEAD -- data/derived/e1* data/derived/e2* data/derived/model-bytes.json docs/img/e1-* docs/img/e2-* \
  || { echo "E1/E2 outputs changed; stopping"; exit 11; }
cp -p "$W/step0-log.md" docs/step0-log.md
git add -- data/derived docs/img docs/step0-log.md
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Add E3 analysis outputs

Built by analysis/run.sh on a clean tree from the 24 VALID E3 runs (runs.csv lists all 72 run folders).
data/derived/MANIFEST.json records the commit and every script, table and image hash.
- data/derived: e3.csv (per model, workload, stack and rate: median of 3 [min-max]), e3-compare.csv,
  e3-max.csv and e3.md; points.csv and runs.csv gain the E3 rows and a pattern column (points.csv also the
  nominal rate);
- docs/img: e3-goodput, e3-ttft-p99 and e3-tpot-p99.
The E1 and E2 outputs are byte-identical to 915cb2c. docs/step0-log.md is brought up to date.

E3 (PROTOCOL section 8 rule, 24 (model, workload, rate) points per metric): goodput shows no clear difference at
17 points; vLLM is better at 5 and SGLang at 2. Max goodput differs only for M1 W1: vLLM 2.97 req/s against
SGLang 2.29 (1.30x). TTFT p99: vLLM better at 10 points, SGLang at 4, no clear difference at 10. TPOT p99: no
clear difference at 19. The widest spread, vLLM M1 W1 at 4.4 req/s (goodput 1.04-3.75), follows the mean SM
clock: 1442 MHz in the best run against 1093 and 1118 MHz in the other two.
EOF
echo "== committed $(git rev-parse --short HEAD) (outputs)"
echo "== log"; git log --oneline -n 5
echo "== left"; git status --short || true
