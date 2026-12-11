#!/usr/bin/env bash
# Commit the path-free harness scripts (repro/install.ps1 put them in the workspace on 2026-12-12 00:00 IST) to the
# LOCAL ~/serving-worklog repo: local commits only, no push, no tag, no attribution lines; there is no remote.
# Drafted 2026-12-12; it runs only with the user's OK. Stops at the first surprise. Commits:
#   1. the five scripts with this laptop's paths taken out (analysis/run.sh, bench/sync.sh, bench/make_order_e7.py,
#      win/run.ps1, win/run-order.ps1; each pinned below by sha256, as is HEAD's copy it replaces) and this script;
#   2. analysis/run.sh (the new one, the author's way) on the then clean tree: every output must be byte-identical to
#      HEAD's except data/derived/MANIFEST.json, which records the new run.sh and the new commit; with
#      docs/step0-log.md.
# Tested beforehand by repro/test-repro.sh (A1-A6) and repro/test-repro.ps1 (B1-B5), both ALL PASS on 2026-12-11.
# Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-repro.sh
set -euo pipefail
export LC_COLLATE=C
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
HEAD0=2770dba    # E7's outputs commit
# repo path : workspace path : HEAD's sha256 (= repro/harness/BASE.sha256) : the installed draft's sha256
FILES="
analysis/run.sh:analysis/run.sh:c63cd153fc385df4233264a8e515718aa5ae573743162bb3c54f9bcdae160e2f:dff8a6b11bb3c0726b84c214bdda532c9c70881d7daf41f81e2965d8f27527be
bench/sync.sh:bench/sync.sh:72a80d1559e2baec73723ec4d41a08208e974a1719689c425ea7f90e53aa2841:44f4ddd1ee74c17f909864f733d28ed8431400876dd2238b7114542c6ff0a3ea
bench/make_order_e7.py:bench/make_order_e7.py:1ee984b3a4b1029b2dbc69c8cf5752de37d56371f9517ac4e9bbc26de5e22c44:4e5db5190d28dd0a420ca4f1c6c52999cdc52b0700e3dade18f67181d72f8a4e
win/run.ps1:run.ps1:877e945bb17054330a98f9212ea6bfc8a4333119ae95ae5920564b71556cae4f:6599fcbdb0430591f8ac6a85fea1ca7f3b333e00fcb81becd88b432d90ebea56
win/run-order.ps1:run-order.ps1:a57b5bfcf5d8b72d1f689692951a76498278ce554b0cf8fe6bf879b5e91849bb:7b41e39f832b22af72d1246714257eedd1a4d4ca41e4fb182f9d54876dffb47b
"
sha() { sha256sum < "$1" | cut -d' ' -f1; }

cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in $HEAD0*) ;; *) echo "HEAD is not $HEAD0; stopping"; exit 4;; esac
! pgrep -f 'vllm serve|sglang.launch_server|nsys profile' >/dev/null || { echo "a server or nsys is running in WSL; stopping"; exit 5; }
[ -z "$(git status --porcelain --untracked-files=all)" ] || { echo "the repo has uncommitted changes; stopping"; exit 6; }
[ ! -e diag/commit-repro.sh ] || { echo "diag/commit-repro.sh is already in the repo; stopping"; exit 7; }
for l in $FILES; do
  IFS=: read -r rp wp old new <<< "$l"
  [ "$(sha "$rp")" = "$old" ] || { echo "HEAD's $rp isn't the pinned copy; stopping"; exit 7; }
  [ "$(sha "$W/$wp")" = "$new" ] || { echo "the workspace's $wp isn't the installed draft; stopping"; exit 7; }
done
# every other harness and analysis file: the workspace's is HEAD's, so neither the copy below nor run.sh's mirror
# step brings anything else in
for f in "$W"/bench/*.py "$W"/bench/*.sh; do cmp -s "$f" "bench/$(basename "$f")" || case "$(basename "$f")" in
  sync.sh|make_order_e7.py) ;; *) echo "bench/$(basename "$f") differs from the workspace; stopping"; exit 8;; esac; done
for f in asus-settings.ps1 gpu-shared-mem.ps1 check-with-spill.ps1 ramp-with-spill.ps1; do
  cmp -s "$W/$f" "win/$f" || { echo "win/$f differs from the workspace; stopping"; exit 8; }; done
for f in "$W"/analysis/*.py "$W"/analysis/*.sh; do b=$(basename "$f"); [ "$b" = run.sh ] && continue
  cmp -s "$f" "analysis/$b" || { echo "analysis/$b differs from the workspace; stopping"; exit 8; }; done
for f in analysis/*.py analysis/*.sh; do [ -f "$W/$f" ] || { echo "$f has no workspace copy; stopping"; exit 8; }; done

# --- 1. the scripts
for l in $FILES; do IFS=: read -r rp wp old new <<< "$l"; cp -p "$W/$wp" "$rp"; done
cp -p "$W/diag/commit-repro.sh" diag/commit-repro.sh
git add -- analysis/run.sh bench/sync.sh bench/make_order_e7.py win/run.ps1 win/run-order.ps1 diag/commit-repro.sh
[ "$(git diff --cached --name-only | sort | tr '\n' ' ')" = "analysis/run.sh bench/make_order_e7.py bench/sync.sh diag/commit-repro.sh win/run-order.ps1 win/run.ps1 " ] \
  || { echo "staged files aren't the expected six; stopping"; exit 9; }
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files; stopping"; exit 9; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Harness scripts find their paths themselves, so a clone can run them

The five scripts that had this laptop's paths written in now work them out, and behave as before when run from the
author's workspace (the Windows folder they are edited in):
- analysis/run.sh: in a clone (bash ~/serving-worklog/analysis/run.sh) it uses the repo's own analysis/ and writes
  nowhere else. Run from a workspace, it mirrors that folder's analysis scripts in and copies the summaries out, as
  before. A clone anywhere other than ~/serving-worklog is refused (the venvs and models are expected there).
- bench/sync.sh: the workspace is the folder above its bench/; run from the repo itself it copies nothing.
- bench/make_order_e7.py: imports analysis/e7.py from the analysis/ next to its own bench/.
- win/run.ps1, win/run-order.ps1: with no bench\ beside them (a clone's win\), the repo's own bench/ runs as it is,
  with no sync step, and Windows-side files go to $env:WORKLOG_WIN_DIR (default ~\serving-worklog-win). The WSL
  distro is $env:WORKLOG_DISTRO (default Ubuntu-24.04) and the repo ~/serving-worklog in it.
No rule, threshold, command line or output changes. Tested in both layouts on scratch clones: analysis/run.sh's
outputs equal the previous commit's from the workspace and from a clone (model-bytes.json differs only in the model
folder path it records, MANIFEST.json is regenerated); make_order_e7.py --stage fit reproduces runs/order-e7-fit.txt
from either place; run-order.ps1 -DryRun lists the same runs as before in either layout; run.ps1 gets through its
setup and stops at its argument check in either layout.
diag/commit-repro.sh makes these commits.
EOF
echo "== committed $(git rev-parse --short HEAD) (scripts)"

# --- 2. run.sh on the clean tree; only MANIFEST.json may change
bash "$W/analysis/run.sh"
[ -z "$(git status --porcelain -- analysis bench win)" ] || { echo "run.sh changed analysis/, bench/ or win/; stopping"; exit 10; }
[ -z "$(git status --porcelain -- docs/img)" ] || { echo "a chart changed; stopping"; exit 10; }
[ -z "$(git status --porcelain --untracked-files=all -- data/derived | grep -v '^ M ')" ] || { echo "new or deleted outputs; stopping"; exit 10; }
changed="$(git diff --name-only HEAD -- data/derived | sort | tr '\n' ' ')"
if [ -n "${DRY_RUN_CLONE:-}" ]; then   # a dry run under another HOME: model-bytes.json records that HOME's ~/models
  [ "$(git diff --numstat HEAD -- data/derived/model-bytes.json | cut -f1,2)" = "$(printf '2\t2')" ] || [ -z "$(git diff --name-only HEAD -- data/derived/model-bytes.json)" ] \
    || { echo "model-bytes.json differs beyond its 2 dir lines; stopping"; exit 10; }
  git checkout -q -- data/derived/model-bytes.json
  changed="$(git diff --name-only HEAD -- data/derived | sort | tr '\n' ' ')"
fi
[ "$changed" = "data/derived/MANIFEST.json " ] || { echo "outputs other than MANIFEST.json changed: $changed; stopping"; exit 10; }
python3 - "$(sha analysis/run.sh)" <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if m["repo_head"] != head or m["repo_dirty_outside_derived"]:
    sys.exit(f"MANIFEST: head {m['repo_head'][:7]} (HEAD {head[:7]}), dirty {m['repo_dirty_outside_derived']}; stopping")
if m["scripts"]["run.sh"] != sys.argv[1]:
    sys.exit("MANIFEST doesn't record the new run.sh; stopping")
print("== MANIFEST: clean tree at", head[:7], "with the new run.sh")
PY
cp -p "$W/step0-log.md" docs/step0-log.md
git add -- data/derived/MANIFEST.json docs/step0-log.md
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 2; stopping"; exit 9; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Rebuild the tables with the path-free analysis/run.sh

Built by the new analysis/run.sh on a clean tree. Every table, summary and chart is byte-identical to the previous
commit's; only data/derived/MANIFEST.json changes, recording this commit and the new run.sh's hash.
docs/step0-log.md is brought up to date, including a fourth Windows bugcheck found on 2026-12-11 in the System
log: 0x10E (VIDEO_MEMORY_MANAGEMENT_INTERNAL) at 18:01 IST on 2026-12-10, between sessions, before E6 began.
EOF
echo "== committed $(git rev-parse --short HEAD) (MANIFEST)"
echo "== log"; git log --oneline -n 4
echo "== left"; git status --short || true
