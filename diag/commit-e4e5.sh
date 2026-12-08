#!/usr/bin/env bash
# Commit E4 + E5 to the LOCAL ~/serving-worklog repo (local commits only, no push, no tag, no attribution lines; there
# is no remote). Run only with the user's go-ahead. Stops at the first surprise. Commits:
#   1. data/raw: every folder that runs/order-e4e5.txt (2026-12-08 03:23-14:20) and runs/order-e4e5-resume.txt (from
#      14:59) produced, unedited: the VALID and INVALID runs, and the one attempt the 09:16 WSL kernel panic stopped;
#   2. the run tooling: diag/start-e4e5.ps1, runs/order-e4e5-resume.txt, runs/order-e4e5-contingent.txt (written by
#      the launcher at the end; it lists no runs), this script. With --with-analysis, also the analysis code (E4/E5:
#      e4.py, e5.py, knobs.py, plot_e4.py, plot_e5.py and the knob columns in collect.py; plus the MI300X part 2
#      additions from the PROTOCOL v1.5 draft, inert unless PLATFORM=mi300x, and analysis/run-mi300x.sh) and the
#      preview hashes diag/e4e5-preview.sha256. Without it, docs/step0-log.md goes in here and the script ends;
#   3. (--with-analysis only) analysis/run.sh on the then clean tree, and its outputs (data/derived, docs/img) with
#      docs/step0-log.md. The E4/E5 outputs must be byte-identical to the preview (diag/e4e5-preview.sha256) and the
#      E0-E3 outputs identical to HEAD.
# Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e4e5.sh [--with-analysis]
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
WITH=no
case "${1:-}" in --with-analysis) WITH=yes;; "") ;; *) echo "usage: commit-e4e5.sh [--with-analysis]"; exit 1;; esac
! grep -q 'TODO''-FILL' "$0" || { echo "this script still has unfilled placeholders; stopping"; exit 1; }
# counted after the order ended (2026-12-08 19:25)
EXPECT_FOLDERS=58; EXPECT_VALID=43; EXPECT_INVALID=14
STOPPED=20261208T034529Z-sglang-M2-W4-E5-default-r1

cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in dea919e*) ;; *) echo "HEAD is not the v1.3 pre-registration commit dea919e; stopping"; exit 4;; esac
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
[ -z "$(git status --porcelain --untracked-files=all -- . ':!data/raw')" ] || { echo "changes outside data/raw; stopping"; exit 7; }
git diff --quiet -- data/raw || { echo "a tracked data/raw file changed; stopping"; exit 8; }
# the harness that ran is the committed one (bench/sync.sh mirrors it before every run)
for f in "$W"/bench/*; do [ -f "$f" ] || continue; cmp -s "$f" "bench/$(basename "$f")" || { echo "bench/$(basename "$f") differs from the workspace; stopping"; exit 9; }; done
cmp -s "$W/run.ps1" win/run.ps1 && cmp -s "$W/run-order.ps1" win/run-order.ps1 || { echo "win scripts differ; stopping"; exit 9; }
cmp -s "$W/runs/order-e4e5.txt" runs/order-e4e5.txt || { echo "runs/order-e4e5.txt differs from the committed order; stopping"; exit 9; }
for f in diag/start-e4e5.ps1 runs/order-e4e5-resume.txt runs/order-e4e5-contingent.txt diag/commit-e4e5.sh; do
  [ -f "$W/$f" ] || { echo "$W/$f missing; stopping"; exit 9; }
done
# the contingent order must list no runs (v1.3: r2/r3 only for a one-repeat pair whose r1 is VALID)
[ -z "$(grep -v -E '^\s*(#|$)' "$W/runs/order-e4e5-contingent.txt")" ] || { echo "contingent order lists runs; stopping"; exit 9; }

# --- 1. E4/E5 raw data
mapfile -t runs < <(git status --porcelain -- data/raw | sed -n 's|^?? data/raw/\([^/]*\)/$|\1|p' | sort)
[ "$(git status --porcelain -- data/raw | wc -l)" = "${#runs[@]}" ] || { echo "data/raw has changes other than new folders; stopping"; exit 8; }
[ "${#runs[@]}" = "$EXPECT_FOLDERS" ] || { echo "expected $EXPECT_FOLDERS new data/raw folders, found ${#runs[@]}; stopping"; exit 8; }
valid=0; invalid=0
knobs='default|kv-4224|maxseqs-15|chunk-1024|chunk-4096|graphs-8|graphs-64|fp8-kv|attn-flashinfer|prefix-off'
for d in "${runs[@]}"; do
  [[ "$d" =~ ^2026120[78]T[0-9]{6}Z-(vllm|sglang)-M2-W[14]-E[45]-($knobs)-r[123]$ ]] || { echo "unexpected folder $d; stopping"; exit 8; }
  if [ -f "data/raw/$d/run.json" ]; then
    v="$(python3 - "data/raw/$d" <<'PY'
import json, re, sys
d = sys.argv[1]
r = json.load(open(d + "/run.json"))
m = re.search(r"-(vllm|sglang)-(M2)-(W[14])-(E[45])-(.+)-r(\d)$", d)
ok = (r.get("stack"), r.get("model"), r.get("workload"), r.get("experiment"), r.get("knob")) == m.groups()[:5]
ok = ok and "--rate" not in r.get("sweep_args", []) and not r.get("test")
print(("VALID" if r["validity"]["valid"] else "INVALID") if ok else "MISMATCH")
PY
)"
    case "$v" in VALID) valid=$((valid + 1));; INVALID) invalid=$((invalid + 1));; *) echo "$d: run.json doesn't match its folder name or isn't a closed-loop run; stopping"; exit 8;; esac
  else
    [ "$d" = "$STOPPED" ] || { echo "$d has no run.json; stopping"; exit 8; }
    [ "$(ls "data/raw/$d" | tr '\n' ' ')" = "server.log telemetry.csv win-gpu-mem.csv win.json " ] || { echo "$d: unexpected files; stopping"; exit 8; }
  fi
done
[ "$valid" = "$EXPECT_VALID" ] && [ "$invalid" = "$EXPECT_INVALID" ] || { echo "found $valid VALID and $invalid INVALID, expected $EXPECT_VALID and $EXPECT_INVALID; stopping"; exit 8; }
echo "== data/raw: $valid VALID, $invalid INVALID, 1 stopped"

git add -- "${runs[@]/#/data/raw/}"
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Add E4 and E5 raw data: 43 VALID runs, 14 INVALID, 1 stopped

data/raw gains every run folder that runs/order-e4e5.txt (2026-12-08, 03:23 to 14:20 IST) and
runs/order-e4e5-resume.txt (14:59 to 19:25) produced, unedited. All on M2, closed loop at c = 1 to 64, driver 621.47,
WSL at 6 GB (PROTOCOL v1.3):

- E4, server knobs on W1: 31 VALID runs. Both stacks' default, kv-4224, maxseqs-15 and chunk-1024, vLLM graphs-8
  and SGLang fp8-kv have 3 VALID repeats each; vLLM chunk-4096 has one (r2).
- 14 INVALID E4 runs, all on condition 7 (no spill) alone:
  - the four one-repeat pairs (vLLM attn-flashinfer and fp8-kv, SGLang chunk-4096 and graphs-64), twice each at
    r1. As v1.3 fixes, their r2 and r3 weren't run; runs/order-e4e5-contingent.txt lists none;
  - vLLM chunk-4096: r1 twice in each session and r3 twice. Dedicated Usage peaked at 7,913 to 7,931 MiB in the
    measured window (limit 7,800); its VALID r2 peaked at 7,653 MiB.
- E5, prefix caching on and off on W4: 12 VALID runs, 3 per cell.
- 1 folder with no run.json: SGLang W4 E5:default r1, stopped at 09:16 when WSL's kernel panicked after its swap
  disk went offline on a full drive C:. Nothing was measured; the next attempt was VALID.

Drive C: filled again at 14:20, when WSL couldn't start for line 35 of 49, so that session ended with no run in
progress and no folder. The resume order holds the 15 r3 lines verbatim, then a re-run of r1 vLLM chunk-4096
(section 7). docs/step0-log.md has the details.
EOF
echo "== committed $(git rev-parse --short HEAD) (raw data)"

# --- 2. tooling (and with --with-analysis, the analysis code)
cp -p "$W/diag/start-e4e5.ps1" "$W/diag/commit-e4e5.sh" diag/
cp -p "$W/runs/order-e4e5-resume.txt" "$W/runs/order-e4e5-contingent.txt" runs/
add2="diag/start-e4e5.ps1 diag/commit-e4e5.sh runs/order-e4e5-resume.txt runs/order-e4e5-contingent.txt"
if [ "$WITH" = yes ]; then
  code_mod="analysis/collect.py analysis/common.py analysis/e0.py analysis/e1.py analysis/e2.py analysis/e3.py analysis/plot_e2.py analysis/plot_e3.py analysis/run.sh analysis/weights.py"
  code_new="analysis/e4.py analysis/e5.py analysis/knobs.py analysis/plot_e4.py analysis/plot_e5.py analysis/run-mi300x.sh"
  cp -p "$W"/analysis/*.py "$W"/analysis/*.sh analysis/
  cp -p "$W/diag/e4e5-preview.sha256" diag/
  mod="$(git diff --name-only -- analysis | sort | tr '\n' ' ')"
  [ "$mod" = "$code_mod " ] || { echo "unexpected modified analysis files: $mod; stopping"; exit 7; }
  new="$(git status --porcelain --untracked-files=all -- analysis | grep '^?? ' | cut -c4- | sort | tr '\n' ' ')"
  [ "$new" = "$code_new " ] || { echo "unexpected new analysis files: $new; stopping"; exit 7; }
  add2="$add2 diag/e4e5-preview.sha256 $code_mod $code_new"
else
  cp -p "$W/step0-log.md" docs/step0-log.md
  add2="$add2 docs/step0-log.md"
fi
git add -- $add2
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 2; stopping"; exit 7; }
git diff --cached --stat | tail -1
if [ "$WITH" = yes ]; then
git commit -q -F - <<'EOF'
E4 and E5 analysis, and the E4/E5 run tooling

analysis/ (PROTOCOL v1.3, section 13):
- knobs.py: the rules E4 and E5 share. A run is used if it is VALID and its server.log shows the knob in effect at
  the knob's KV size; a comparison needs 3 used repeats on each side (section 8's rule); a repeat is done once it has
  a VALID run or 2 attempts; a one-repeat pair whose r1 is VALID awaits its contingent r2 and r3; a cell whose every
  attempt failed for the same reason is reported as not fitting this GPU.
- e4.py: each knob against the same stack's in-session default, the six further comparisons fixed in v1.3, vLLM vs
  SGLang at each knob, and a reproducibility check of E4's default against E2's M2 W1 runs. e5.py: prefix caching
  off against on per stack, and the two stacks with caching on and off. Both exit 1 while planned runs are due.
- plot_e4.py, plot_e5.py: knob / default (caching off / on) per stack against c, on a log ratio axis. Their tick
  labels and empty-panel notes were changed after the first preview (labels overlapped on wide axes, and "yet" read
  wrongly once every planned run was done); no number or rule changed.
- collect.py: points.csv and runs.csv gain experiment and knob columns; a knob run's KV-limited flag uses its own KV
  size and, in W4 with prefix caching on, holds the shared prefix once (common.kv_limited).
- run.sh runs e4.py, e5.py and their plots once any E4 or E5 run is in data/raw.

Also in analysis/, inert unless PLATFORM=mi300x: the #7 part 2 (MI300X) additions drafted for PROTOCOL v1.5, which
isn't committed or pre-registered yet. These are the data/raw-mi300x paths, per-run KV limits (common.limits), the
bandwidth from step 0, short cells (fewer than 3 VALID repeats) marked in e1 to e3, E0 from the VM's template
lengths, M3's vision and MTP weights kept out of weights.py's bytes read per step, and run-mi300x.sh. Part 1's
outputs are byte-identical with them. e1.py and plot_e2.py change from CRLF to LF line endings, so their diffs look
larger than they are.

diag/start-e4e5.ps1 ran the order. It is a copy of start-e3.ps1: it calls run-order.ps1 again after cooldown-gate
refusals, then writes and runs the contingent order; -OrderFile was added for the resume.
runs/order-e4e5-resume.txt is the resume order; runs/order-e4e5-contingent.txt is the contingent order the launcher
wrote (no runs). diag/e4e5-preview.sha256 holds the preview's hashes of the E4/E5 outputs, which the next commit must
match. diag/commit-e4e5.sh makes these commits.
EOF
else
git commit -q -F - <<'EOF'
E4/E5 run tooling, and the step-0 log

diag/start-e4e5.ps1 ran the order. It is a copy of start-e3.ps1: it calls run-order.ps1 again after cooldown-gate
refusals, then writes and runs the contingent order; -OrderFile was added for the resume.
runs/order-e4e5-resume.txt is the resume order; runs/order-e4e5-contingent.txt is the contingent order the launcher
wrote (no runs). diag/commit-e4e5.sh makes these commits. docs/step0-log.md is brought up to date.

The E4/E5 analysis code and outputs aren't committed yet: the workspace's analysis/ also carries the #7 part 2
(MI300X) draft, which waits for PROTOCOL v1.5.
EOF
fi
echo "== committed $(git rev-parse --short HEAD) (tooling$([ "$WITH" = yes ] && echo ' and analysis code'))"
[ "$WITH" = yes ] || { echo "== log"; git log --oneline -n 4; echo "== left"; git status --short || true; exit 0; }

# --- 3. run.sh on the clean tree, then its outputs
bash "$W/analysis/run.sh"
sha256sum -c --quiet diag/e4e5-preview.sha256 || { echo "E4/E5 outputs differ from the preview; stopping before commit 3"; exit 10; }
python3 - <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if m["repo_head"] != head or m["repo_dirty_outside_derived"]:
    sys.exit(f"MANIFEST: head {m['repo_head'][:7]} (HEAD {head[:7]}), dirty {m['repo_dirty_outside_derived']}; stopping")
print("== MANIFEST: clean tree at", head[:7])
PY
git diff --quiet HEAD -- data/derived/e0* data/derived/e1* data/derived/e2* data/derived/e3* data/derived/model-bytes.json \
  docs/img/e1-* docs/img/e2-* docs/img/e3-* || { echo "E0-E3 outputs changed; stopping"; exit 11; }
cp -p "$W/step0-log.md" docs/step0-log.md
git add -- data/derived docs/img docs/step0-log.md
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 3; stopping"; exit 7; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Add E4 and E5 analysis outputs

Built by analysis/run.sh on a clean tree; the E4/E5 files are byte-identical to the preview hashes in
diag/e4e5-preview.sha256. data/derived/MANIFEST.json records the commit and every script, table and image hash.
- data/derived: e4-runs.csv, e4.csv, e4-compare.csv, e4.md, e5-runs.csv, e5.csv, e5-compare.csv and e5.md;
  points.csv and runs.csv gain the 58 E4/E5 run folders and experiment and knob columns;
- docs/img: e4-throughput, e4-ttft, e4-tpot and e5-prefix.
The E0 to E3 outputs are byte-identical to dea919e. docs/step0-log.md is brought up to date.

E4 (section 8 rule; per metric, 56 knob x c points against the in-session default with 3 used repeats a side):
- output tok/s differs clearly at 7: kv-4224 is worse at c = 16 and 32 on vLLM (1.46x, 1.28x) and from c = 16 on
  SGLang (1.18x to 1.21x); vLLM maxseqs-15 is better at c = 32 and 64 (1.18x, 1.12x);
- TTFT p50 at 13 (6 better, 7 worse): kv-4224 worse from c = 16 on both stacks; chunk-1024 better at c = 8 and 16
  on both, and at c = 32 on vLLM;
- TPOT p50 at 8 (7 better): kv-4224 and vLLM maxseqs-15 better at high c; SGLang chunk-1024 worse at c = 8;
- goodput: chunk-1024 raises it at c = 8 and 16 on both stacks (vLLM 0.17 to 0.72 and 0.26 to 0.63 req/s, SGLang
  0.34 to 0.88 and 0.12 to 0.44).
vLLM attn-flashinfer and fp8-kv, and SGLang chunk-4096 and graphs-64, don't fit this 8 GB GPU under the spill rule;
vLLM chunk-4096 has 1 used repeat of 3, so it isn't compared. E4's default shows no clear difference from E2's M2 W1
runs at any c on either stack (output tok/s, TPOT p50, TTFT p50), across the driver, Windows and WSL changes.

E5 (42 stack x c x metric points): caching off is worse at 31 and better at 4, with no clear difference at 7. With
caching off, output throughput is 3.98x to 4.79x lower at c = 16 to 64 on both stacks, and TTFT p50 is 5.3x to 17.5x
higher at every c. TPOT p50 is lower with caching off at c = 32 and 64 on both stacks (vLLM 1.16x and 1.38x, SGLang
1.42x and 1.44x).
EOF
echo "== committed $(git rev-parse --short HEAD) (outputs)"
echo "== log"; git log --oneline -n 5
echo "== left"; git status --short || true
