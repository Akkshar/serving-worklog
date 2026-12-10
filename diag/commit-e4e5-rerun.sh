#!/usr/bin/env bash
# Commit the vLLM chunk-4096 re-run to the LOCAL ~/serving-worklog repo (local commits only, no push, no tag, no
# attribution lines; there is no remote). Written 2026-12-10 after the user's go-ahead ("Go ahead and commit the
# re-run data too"). Stops at the first surprise. Commits:
#   1. data/raw: the 5 folders runs/order-e4e5-rerun.txt produced, unedited: the 2026-12-08 launch's cooldown-gate stop
#      (no run.json) and the 4 runs of 2026-12-10 02:45-03:40 IST, all INVALID on condition 7 alone;
#   2. the re-run's tooling: runs/order-e4e5-rerun.txt, diag/wait-idle-e4e5.ps1, the preview hashes
#      diag/e4e5-rerun-preview.sha256 (36 outputs from 015eb89's analysis code) and this script;
#   3. analysis/run.sh on the then clean tree, and its outputs (data/derived, docs/img) with docs/step0-log.md. Every
#      output must match the preview hashes, and only e4.md, e4-runs.csv, points.csv, runs.csv and MANIFEST.json may
#      differ from HEAD.
# Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e4e5-rerun.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
! grep -q 'TODO''-FILL' "$0" || { echo "this script still has unfilled placeholders; stopping"; exit 1; }
GATE=20261208T162458Z-vllm-M2-W1-E4-chunk-4096-r1
RUNS="20261209T211509Z-vllm-M2-W1-E4-chunk-4096-r1 20261209T212911Z-vllm-M2-W1-E4-chunk-4096-r1
20261209T214321Z-vllm-M2-W1-E4-chunk-4096-r3 20261209T215734Z-vllm-M2-W1-E4-chunk-4096-r3"
# DRY_PREVIEW: for a dry run on a clone under another HOME only (model-bytes.json records the ~/models path)
PV="${DRY_PREVIEW:-$W/diag/e4e5-rerun-preview.sha256}"
HARNESS=a4a189d   # the committed harness the re-run ran on (PROTOCOL v1.4; nothing of E6 or E7 was installed until 03:42)

cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in 015eb89*) ;; *) echo "HEAD is not the v1.6 pre-registration commit 015eb89; stopping"; exit 4;; esac
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
[ -z "$(git status --porcelain --untracked-files=all -- . ':!data/raw')" ] || { echo "changes outside data/raw; stopping"; exit 7; }
git diff --quiet -- data/raw || { echo "a tracked data/raw file changed; stopping"; exit 8; }
# the workspace's harness and analysis code are HEAD's, so run.sh's mirror step changes nothing
for f in "$W"/bench/*.py "$W"/bench/*.sh; do cmp -s "$f" "bench/$(basename "$f")" || { echo "bench/$(basename "$f") differs from the workspace; stopping"; exit 9; }; done
cmp -s "$W/run.ps1" win/run.ps1 && cmp -s "$W/run-order.ps1" win/run-order.ps1 || { echo "win scripts differ; stopping"; exit 9; }
for f in "$W"/analysis/*.py "$W"/analysis/*.sh; do cmp -s "$f" "analysis/$(basename "$f")" || { echo "analysis/$(basename "$f") differs from the workspace; stopping"; exit 9; }; done
for f in analysis/*.py analysis/*.sh; do [ -f "$W/$f" ] || { echo "$f has no workspace copy; stopping"; exit 9; }; done
# the launcher and the contingent order it rewrote are the committed ones
cmp -s "$W/diag/start-e4e5.ps1" diag/start-e4e5.ps1 && cmp -s "$W/runs/order-e4e5-contingent.txt" runs/order-e4e5-contingent.txt \
  || { echo "start-e4e5.ps1 or the contingent order differs from HEAD; stopping"; exit 9; }
[ -f "$PV" ] || { echo "$PV missing; stopping"; exit 9; }
for f in runs/order-e4e5-rerun.txt diag/wait-idle-e4e5.ps1 diag/e4e5-rerun-preview.sha256 diag/commit-e4e5-rerun.sh; do
  [ -f "$W/$f" ] || { echo "$W/$f missing; stopping"; exit 9; }
  [ ! -e "$f" ] || { echo "$f is already in the repo; stopping"; exit 9; }
done
# the re-run order's run lines are the pre-registered order's vLLM chunk-4096 r1 and r3 lines, verbatim and in order
want="$(grep -E '^[13] vllm M2 W1 \S+ E4:chunk-4096\s*$' runs/order-e4e5.txt || true)"
got="$(grep -v -E '^\s*(#|$)' "$W/runs/order-e4e5-rerun.txt" | tr -d '\r')"
[ -n "$want" ] && [ "$got" = "$want" ] || { echo "runs/order-e4e5-rerun.txt isn't the r1 and r3 lines of runs/order-e4e5.txt; stopping"; exit 9; }

# --- 1. the re-run's raw data
mapfile -t new < <(git status --porcelain -- data/raw | sed -n 's|^?? data/raw/\([^/]*\)/$|\1|p' | sort)
[ "$(git status --porcelain -- data/raw | wc -l)" = "${#new[@]}" ] || { echo "data/raw has changes other than new folders; stopping"; exit 8; }
[ "${new[*]}" = "$(echo $GATE $RUNS | tr ' ' '\n' | sort | tr '\n' ' ' | sed 's/ $//')" ] || { echo "new data/raw folders aren't the 5 expected: ${new[*]}; stopping"; exit 8; }
[ "$(ls "data/raw/$GATE" | tr '\n' ' ')" = "win-gpu-mem.csv win.json " ] || { echo "$GATE: unexpected files; stopping"; exit 8; }
for d in $RUNS; do
  python3 - "data/raw/$d" "$HARNESS" <<'PY' || { echo "$d: check failed; stopping"; exit 8; }
import hashlib, json, re, subprocess, sys
d, harness = sys.argv[1], sys.argv[2]
r = json.load(open(d + "/run.json"))
m = re.search(r"-(vllm)-(M2)-(W1)-(E4)-(chunk-4096)-r([13])$", d)
assert m, "folder name"
assert (r["stack"], r["model"], r["workload"], r["experiment"], r["knob"]) == m.groups()[:5], "run.json != folder name"
assert "--rate" not in r["sweep_args"] and not r.get("test"), "not a closed-loop dataset run"
v = r["validity"]
assert v["valid"] is False and [k for k, ok in v["conditions"].items() if not ok] == ["7_no_spill"], "not INVALID on condition 7 alone"
for f, s in r["harness_sha256"].items():
    p = subprocess.run(["git", "show", f"{harness}:{f if '/' in f else 'bench/' + f}"], capture_output=True)
    assert p.returncode == 0 and hashlib.sha256(p.stdout).hexdigest() == s, f"harness file {f} isn't {harness}'s"
print(f"   {d}: INVALID on 7_no_spill, Dedicated {v['spill']['dedicated_max_measured_mib']:,} MiB, harness = {harness}")
PY
done
echo "== data/raw: 4 runs INVALID on condition 7 alone, 1 cooldown-gate stop"

git add -- "${new[@]/#/data/raw/}"
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Add the vLLM chunk-4096 re-run's raw data: 4 INVALID runs, 1 gate stop

data/raw gains the 5 folders that runs/order-e4e5-rerun.txt produced, unedited. After the E4/E5 data (5820ea2) the
vLLM M2 W1 E4:chunk-4096 cell had r2 VALID only, so the user chose to re-run it ("Yes, re-run them"). The order holds
that cell's r1 and r3 lines from the pre-registered runs/order-e4e5.txt, verbatim; run-order.ps1 re-runs each
INVALID line once (PROTOCOL section 7). The harness was a4a189d's (each run.json's harness_sha256), driver 621.47,
WSL at 6 GB, as for the rest of E4.

- 2026-12-08 21:54 IST: the first launch stopped at the cooldown gate. Its folder has win.json and win-gpu-mem.csv
  only; nothing was measured.
- 2026-12-10 02:45 to 03:40 IST: 4 runs (r1, its re-run, r3, its re-run), all INVALID on condition 7 (no spill)
  alone. Dedicated Usage peaked at 7,913, 7,877, 7,931 and 7,931 MiB in the measured window (limit 7,800 MiB);
  shared memory stayed at 84 MiB. Every other condition passed, with exact tokens and no errors.

The cell now has r2 VALID (7,653 MiB) and 10 INVALID attempts at r1 and r3, all on condition 7, so it stays
incomplete (1 used repeat of 3) and isn't compared. docs/step0-log.md has the details.
EOF
echo "== committed $(git rev-parse --short HEAD) (raw data)"

# --- 2. tooling
cp -p "$W/runs/order-e4e5-rerun.txt" runs/
cp -p "$W/diag/wait-idle-e4e5.ps1" "$W/diag/commit-e4e5-rerun.sh" diag/
cp -p "$PV" diag/e4e5-rerun-preview.sha256
git add -- runs/order-e4e5-rerun.txt diag/wait-idle-e4e5.ps1 diag/e4e5-rerun-preview.sha256 diag/commit-e4e5-rerun.sh
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 2; stopping"; exit 7; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
The chunk-4096 re-run's order, watcher and preview hashes

- runs/order-e4e5-rerun.txt: the re-run order (written 2026-12-08 21:48), the r1 and r3 lines of vLLM chunk-4096
  from runs/order-e4e5.txt, verbatim.
- diag/wait-idle-e4e5.ps1: started diag/start-e4e5.ps1 -OrderFile runs/order-e4e5-rerun.txt once the laptop had
  been idle for 10 minutes in a row: CPU below 15 %, GPU at or below 50 C with nothing on it, AC power, Steam
  closed, drive C: with 10 GB free, Windows Search stopped. It only decides when to start; the launcher, the
  cooldown gate and the bench files are unchanged and still do every check.
- diag/e4e5-rerun-preview.sha256: the hashes of the 36 analysis outputs from a preview on 015eb89's analysis code
  and the repo's data/raw, which the next commit must match.
- diag/commit-e4e5-rerun.sh makes these commits.
EOF
echo "== committed $(git rev-parse --short HEAD) (tooling)"

# --- 3. run.sh on the clean tree, then its outputs
bash "$W/analysis/run.sh"
sha256sum -c --quiet diag/e4e5-rerun-preview.sha256 || { echo "outputs differ from the preview; stopping before commit 3"; exit 10; }
echo "== every output matches the preview ($(wc -l < diag/e4e5-rerun-preview.sha256) files)"
python3 - <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if m["repo_head"] != head or m["repo_dirty_outside_derived"]:
    sys.exit(f"MANIFEST: head {m['repo_head'][:7]} (HEAD {head[:7]}), dirty {m['repo_dirty_outside_derived']}; stopping")
print("== MANIFEST: clean tree at", head[:7])
PY
[ -z "$(git status --porcelain --untracked-files=all -- data/derived docs/img | grep -v '^ M ')" ] || { echo "new or deleted output files; stopping"; exit 11; }
changed="$(git diff --name-only HEAD -- data/derived docs/img | sort | tr '\n' ' ')"
[ -z "${DRY_PREVIEW:-}" ] || changed="${changed/data\/derived\/model-bytes.json /}"   # the clone's ~/models path
[ "$changed" = "data/derived/MANIFEST.json data/derived/e4-runs.csv data/derived/e4.md data/derived/points.csv data/derived/runs.csv " ] \
  || { echo "unexpected changed outputs: $changed; stopping"; exit 11; }
cp -p "$W/step0-log.md" docs/step0-log.md
git add -- data/derived docs/step0-log.md
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 3; stopping"; exit 7; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Rebuild the analysis outputs with the chunk-4096 re-run

Built by analysis/run.sh on a clean tree; every output is byte-identical to diag/e4e5-rerun-preview.sha256 (36
files), and data/derived/MANIFEST.json records the commit and every script, table and image hash. Only these change:
- e4.md: vLLM chunk-4096 now has 11 attempts (1 VALID, 10 INVALID) and still 1 used repeat of 3, so it stays
  incomplete and isn't compared;
- e4-runs.csv gains the 4 runs, points.csv their 28 points, and runs.csv the 5 folders (the gate stop as STOPPED).
Every chart and every E0 to E3 and E5 output is byte-identical to 015eb89. docs/step0-log.md is brought up to date.
EOF
echo "== committed $(git rev-parse --short HEAD) (outputs)"
echo "== log"; git log --oneline -n 5
echo "== left"; git status --short || true
