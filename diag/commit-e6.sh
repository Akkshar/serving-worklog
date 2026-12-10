#!/usr/bin/env bash
# Commit the E6 dataset (PROTOCOL v1.5, runs/order-e6.txt) to the LOCAL ~/serving-worklog repo: local commits only, no
# push, no tag, no attribution lines; there is no remote. Drafted 2026-12-10 23:xx while E6 ran (user: "Go on with
# drafting the e6 data commit script"); it runs only with the user's OK. Stops at the first surprise. Commits:
#   1. data/raw: every folder the E6 order produced, unedited (VALID, INVALID and cooldown-gate stops). Each must be
#      an E6 node or graph run on HEAD's harness, every line of runs/order-e6.txt must have exactly one VALID run,
#      and each VALID run's nsys report (kept outside git, in ~/serving-worklog-traces) must match run.json's sha256;
#   2. the tooling: diag/start-e6.ps1, diag/wait-idle-e6.ps1, the preview hashes diag/e6-preview.sha256, this
#      script, and win/run-order.ps1's resume key fix (2026-12-11; bench/sync.sh copied it into the repo when the
#      eighth run started, so it is the only change allowed outside data/raw);
#   3. analysis/run.sh on the then clean tree, and its outputs (data/derived) with docs/step0-log.md. Every output
#      must match the preview hashes, and only the files in EXPECT_CHANGED / EXPECT_NEW may differ from HEAD.
# It refuses while any non-E6 folder is new in data/raw (E7's would put E7 tables into E6's outputs commit), while a
# server runs in WSL, and while a placeholder is left (they were filled after the preview).
# Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e6.sh
set -euo pipefail
export LC_COLLATE=C   # sorted lists below compare as plain bytes
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
! grep -q 'TODO''-FILL' "$0" || { echo "this script still has unfilled placeholders; stopping"; exit 1; }
HEAD0=0589c36    # the chunk-4096 re-run's outputs commit; bench/ there = 015eb89's (PROTOCOL v1.6), which E6 ran on
TRACES="$HOME/serving-worklog-traces"
# outputs that must differ from HEAD after run.sh (besides MANIFEST.json), and the new ones; from the preview
EXPECT_CHANGED="data/derived/points.csv data/derived/runs.csv"   # filled 2026-12-11 from the preview
EXPECT_NEW="data/derived/e6-kernels.csv data/derived/e6-shares.csv data/derived/e6-steps.csv data/derived/e6.md"
# DRY_PREVIEW: for a dry run on a clone under another HOME only (model-bytes.json records the ~/models path)
PV="${DRY_PREVIEW:-$W/diag/e6-preview.sha256}"

cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in $HEAD0*) ;; *) echo "HEAD is not $HEAD0; stopping"; exit 4;; esac
! pgrep -f 'vllm serve|sglang.launch_server|nsys profile' >/dev/null || { echo "a server or nsys is running in WSL; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
[ "$(git status --porcelain --untracked-files=all -- . ':!data/raw')" = " M win/run-order.ps1" ] || {
  echo "changes outside data/raw other than win/run-order.ps1's resume key fix; stopping"; exit 7; }
git diff -- win/run-order.ps1 | grep -q '^+  \$key = "\$rep \$stack \$model \$wl \$pattern \$tag \$list"$' || {
  echo "win/run-order.ps1's change isn't the resume key fix; stopping"; exit 7; }
git diff --quiet -- data/raw || { echo "a tracked data/raw file changed; stopping"; exit 8; }
# the workspace's harness and analysis code are HEAD's, so run.sh's mirror step changes nothing
for f in "$W"/bench/*.py "$W"/bench/*.sh; do cmp -s "$f" "bench/$(basename "$f")" || { echo "bench/$(basename "$f") differs from the workspace; stopping"; exit 9; }; done
cmp -s "$W/run.ps1" win/run.ps1 && cmp -s "$W/run-order.ps1" win/run-order.ps1 || { echo "win scripts differ; stopping"; exit 9; }
for f in "$W"/analysis/*.py "$W"/analysis/*.sh; do cmp -s "$f" "analysis/$(basename "$f")" || { echo "analysis/$(basename "$f") differs from the workspace; stopping"; exit 9; }; done
for f in analysis/*.py analysis/*.sh; do [ -f "$W/$f" ] || { echo "$f has no workspace copy; stopping"; exit 9; }; done
cmp -s "$W/runs/order-e6.txt" runs/order-e6.txt || { echo "the workspace's runs/order-e6.txt differs from the committed one; stopping"; exit 9; }
[ -f "$PV" ] || { echo "$PV missing; stopping"; exit 9; }
for f in diag/start-e6.ps1 diag/wait-idle-e6.ps1 diag/e6-preview.sha256 diag/commit-e6.sh; do
  [ -f "$W/$f" ] || { echo "$W/$f missing; stopping"; exit 9; }
  [ ! -e "$f" ] || { echo "$f is already in the repo; stopping"; exit 9; }
done

# --- 1. E6's raw data
mapfile -t new < <(git status --porcelain -- data/raw | sed -n 's|^?? data/raw/\([^/]*\)/$|\1|p' | sort)
[ "$(git status --porcelain -- data/raw | wc -l)" = "${#new[@]}" ] || { echo "data/raw has changes other than new folders; stopping"; exit 8; }
[ "${#new[@]}" -gt 0 ] || { echo "no new data/raw folders; stopping"; exit 8; }
for d in "${new[@]}"; do
  [[ "$d" =~ ^[0-9]{8}T[0-9]{6}Z-(vllm|sglang)-M2-W1-E6-(node|graph)-r1$ ]] || {
    echo "new folder $d isn't an E6 node or graph run (E7 or E6:torch?): commit E6 before E7 runs land; stopping"; exit 8; }
done
MSG1=$(mktemp)
python3 - "$HEAD0" "$TRACES" "$MSG1" "${new[@]}" <<'PY' || { echo "E6 run checks failed; stopping"; exit 8; }
import datetime, hashlib, json, os, re, subprocess, sys
head, traces, msg, folders = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
order = []
for line in open("runs/order-e6.txt"):
    line = line.split("#")[0].split()
    if line:
        rep, stack, model, wl, c, ek = line
        order.append((stack, int(c), ek.split(":")[1]))
assert len(order) == 8 and len(set(order)) == 8, "runs/order-e6.txt isn't 8 distinct cells"
valid, lines, problems = {}, [], []
for d in folders:
    p = "data/raw/" + d
    ist = (datetime.datetime.strptime(d[:16], "%Y%m%dT%H%M%SZ") + datetime.timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M")
    if not os.path.exists(p + "/run.json"):
        files = sorted(os.listdir(p))
        if files != ["win-gpu-mem.csv", "win.json"]:
            problems.append(f"{d}: no run.json and unexpected files {files}"); continue
        lines.append(f"- {ist} IST: cooldown-gate stop, nothing measured (win.json and win-gpu-mem.csv only)"); continue
    r = json.load(open(p + "/run.json"))
    m = re.search(r"-(vllm|sglang)-(M2)-(W1)-(E6)-(node|graph)-r1$", d)
    if (r["stack"], r["model"], r["workload"], r["experiment"], r["knob"]) != m.groups():
        problems.append(f"{d}: run.json doesn't match the folder name"); continue
    a = r["sweep_args"]
    if "--rate" in a or r.get("test") or "--concurrency" not in a:
        problems.append(f"{d}: not a closed-loop dataset run"); continue
    c = int(a[a.index("--concurrency") + 1])
    for f, s in r["harness_sha256"].items():
        g = subprocess.run(["git", "show", f"{head}:{f if '/' in f else 'bench/' + f}"], capture_output=True)
        if g.returncode or hashlib.sha256(g.stdout).hexdigest() != s:
            problems.append(f"{d}: harness file {f} isn't {head}'s")
    v = r["validity"]
    cell = (r["stack"], c, r["knob"])
    if cell not in order:
        problems.append(f"{d}: cell {cell} isn't in runs/order-e6.txt"); continue
    peak = (v.get("spill") or {}).get("dedicated_max_measured_mib")
    if v["valid"]:
        pr = r["profile"]
        if pr.get("error") or pr.get("export_exit") != 0 or pr.get("extract_exit") != 0 or pr.get("level") != r["knob"]:
            problems.append(f"{d}: profile error / export / extract / level: {pr.get('error')} {pr.get('export_exit')} {pr.get('extract_exit')} {pr.get('level')}")
        for f in ("gpu.csv.gz", "nvtx.csv.gz", "trace.json", "trigger.json", "trigger.log", "extract.log"):
            if not os.path.exists(f"{p}/{f}"): problems.append(f"{d}: {f} missing")
        rep = pr["report"]
        want = os.path.join(traces, d, "trace.nsys-rep")   # traces = ~/serving-worklog-traces (a link to it in a dry run)
        if not rep["path"].endswith(f"/serving-worklog-traces/{d}/trace.nsys-rep") or not os.path.exists(want) or os.path.getsize(want) != rep["bytes"] or sha(want) != rep["sha256"]:
            problems.append(f"{d}: the nsys report outside git is missing or doesn't match run.json")
        if cell in valid: problems.append(f"{d}: a second VALID run of {cell} (first {valid[cell]})")
        valid[cell] = d
        lines.append(f"- {ist} IST: {r['stack']} c = {c}, {r['knob']} level: VALID, Dedicated peak {peak:,} MiB")
    else:
        bad = [k for k, ok in v["conditions"].items() if not ok]
        lines.append(f"- {ist} IST: {r['stack']} c = {c}, {r['knob']} level: INVALID on {', '.join(bad)}"
                     + (f", Dedicated peak {peak:,} MiB" if peak else ""))
missing = [o for o in order if o not in valid]
if missing: problems.append(f"order lines without a VALID run: {missing}")
if problems:
    print("\n".join("   " + x for x in problems)); sys.exit(1)
n_inv = sum(" INVALID " in l for l in lines); n_stop = sum("gate stop" in l for l in lines)
with open(msg, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"   {len(folders)} folders: {len(valid)} VALID (every order line once), {n_inv} INVALID, {n_stop} gate stops;"
      " nsys reports outside git match run.json")
PY
echo "== data/raw: E6 checks pass"
git add -- "${new[@]/#/data/raw/}"
git diff --cached --stat | tail -1
{ cat <<'EOF'
Add E6's raw data: where the time goes, 8 cells VALID

data/raw gains the folders that runs/order-e6.txt (PROTOCOL v1.5) produced, unedited. Each VALID run holds the
extractor's gpu.csv.gz (one row per GPU activity), nvtx.csv.gz (vLLM's step labels), trace.json, the trigger's
files and run.json's profile record. The nsys reports and their SQLite exports stay outside git, in
~/serving-worklog-traces/<run_id>/ (the user's decision, 2026-12-09); each VALID run's report matched the size and
sha256 in its run.json at commit time. The harness is 015eb89's (each run.json's harness_sha256), driver 621.47,
nsys 2026.6.1.251, WSL at 6 GB, as for E4 and E5.

The runs, in IST:
EOF
  cat "$MSG1"
  cat <<'EOF'

E6 was started directly at 2026-12-10 22:15 IST with the user's OK while the Dia browser was open (about 10 % of
one core); the launcher's CPU < 15 % idle rule is launch policy, not one of the seven validity conditions. After
the cooldown gate refused once (23:32), the resumed session skipped "vllm M2 W1 16 E6:graph": run-order.ps1's
resume key left out the concurrency, so the VALID c = 1 run counted for it. The key was fixed (next commit) and
that eighth cell ran on its own at 2026-12-11 00:35 IST, on the same harness. docs/step0-log.md has the details.
EOF
} | git commit -q -F -
rm -f "$MSG1"
echo "== committed $(git rev-parse --short HEAD) (raw data)"

# --- 2. tooling
cp -p "$W/diag/start-e6.ps1" "$W/diag/wait-idle-e6.ps1" "$W/diag/commit-e6.sh" diag/
cp -p "$PV" diag/e6-preview.sha256
cmp -s "$W/run-order.ps1" win/run-order.ps1 || { echo "win/run-order.ps1 changed since the precheck; stopping"; exit 7; }
git add -- diag/start-e6.ps1 diag/wait-idle-e6.ps1 diag/e6-preview.sha256 diag/commit-e6.sh win/run-order.ps1
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 2; stopping"; exit 7; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
E6's launcher, idle watcher and preview hashes; fix run-order.ps1's resume key

- diag/start-e6.ps1: runs run-order.ps1 on runs/order-e6.txt and calls it again after a cooldown-gate refusal
  (run with -MaxRelaunch 10), logging the E6 cells VALID before and after.
- diag/wait-idle-e6.ps1: starts start-e6.ps1 once the laptop has been idle for a set time: CPU below a threshold, GPU
  at or below 50 C with nothing on it, AC power, Steam closed, drive C: with 10 GB free, Windows Search stopped. It
  only decides when to start; the cooldown gate and the bench files still do every check. The dataset itself was
  started directly with start-e6.ps1 (see the raw data commit).
- diag/e6-preview.sha256: the hashes of the analysis outputs from a preview on HEAD's analysis code and the repo's
  data/raw, which the next commit must match.
- diag/commit-e6.sh makes these commits.
- win/run-order.ps1: the resume key now holds the line's concurrency or rate list too (from run.json's sweep_args).
  Before, two lines that differed only in that list shared a key, so after E6's cooldown-gate refusal the resumed
  session took "vllm M2 W1 16 E6:graph" as done because "vllm M2 W1 1 E6:graph" was VALID. The lookup uses the
  same rules as bench/valid_cells.py, run from run-order.ps1 itself, so no bench file (each hashed into run.json)
  changes. A dry run on runs/order-e1e2.txt, order-e3.txt and order-e4e5.txt picks the same lines as before.
EOF
echo "== committed $(git rev-parse --short HEAD) (tooling)"

# --- 3. run.sh on the clean tree, then its outputs
bash "$W/analysis/run.sh"
sha256sum -c --quiet diag/e6-preview.sha256 || { echo "outputs differ from the preview; stopping before commit 3"; exit 10; }
echo "== every output matches the preview ($(wc -l < diag/e6-preview.sha256) files)"
python3 - <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if m["repo_head"] != head or m["repo_dirty_outside_derived"]:
    sys.exit(f"MANIFEST: head {m['repo_head'][:7]} (HEAD {head[:7]}), dirty {m['repo_dirty_outside_derived']}; stopping")
print("== MANIFEST: clean tree at", head[:7])
PY
[ -z "$(git status --porcelain -- docs/img)" ] || { echo "a chart changed (E6 makes tables only); stopping"; exit 11; }
newf="$(git status --porcelain --untracked-files=all -- data/derived | sed -n 's|^?? ||p' | sort | tr '\n' ' ')"
[ "$newf" = "$EXPECT_NEW " ] || { echo "unexpected new outputs: $newf; stopping"; exit 11; }
[ -z "$(git status --porcelain --untracked-files=all -- data/derived | grep -v -E '^( M|\?\?) ')" ] || { echo "deleted or odd output files; stopping"; exit 11; }
changed="$(git diff --name-only HEAD -- data/derived | sort | tr '\n' ' ')"
[ -z "${DRY_PREVIEW:-}" ] || changed="${changed/data\/derived\/model-bytes.json /}"   # the clone's ~/models path
[ "$changed" = "data/derived/MANIFEST.json $EXPECT_CHANGED " ] || { echo "unexpected changed outputs: $changed; stopping"; exit 11; }
cp -p "$W/step0-log.md" docs/step0-log.md
git add -- data/derived docs/step0-log.md
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 3; stopping"; exit 7; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
Build E6's tables: where the time goes

Built by analysis/run.sh on a clean tree; every output is byte-identical to diag/e6-preview.sha256, and
data/derived/MANIFEST.json records the commit and every script, table and image hash. New: e6-steps.csv,
e6-shares.csv, e6-kernels.csv and e6.md (analysis/e6.py, from each run's gpu.csv.gz and nvtx.csv.gz; tables only,
no charts). runs.csv and points.csv gain the nine E6 rows (eight VALID runs and the cooldown-gate stop); no
existing row changes. Every chart and every E0 to E5 output not named here is byte-identical to the previous commit.

What e6.md shows, one run per cell (so no ranges, and no difference is called clear):
- In decode-only steps, GEMM takes 81.4 to 91.7 % of kernel time: the AWQ (Marlin) layers 64.2 to 71.8 %, the FP16
  LM head 17.2 to 19.9 %. Attention takes 4.6 to 14.0 %, sampling at most 0.2 %.
- At c = 1 a decode step takes 14.41 ms (vLLM) and 14.37 ms (SGLang), with the GPU idle 0.8 % of the window.
- SGLang at c = 16: its graph-level decode step (32.26 ms) is 1.396 x the ITL p50 of its untraced pre-capture
  requests (23.11 ms), above the 1.10 bar, so its step timing and gaps are reported as inflated by tracing
  (PROTOCOL v1.5). The other seven runs are at 1.013 to 1.173 (the node-level run at 1.173; the bar is for
  graph-level traces).
- Every pre-capture ITL p50 is below E4:default's slowest repeat (0.70 to 0.93 x): no sign that nsys slows the
  server before the capture starts. docs/step0-log.md is
brought up to date.
EOF
echo "== committed $(git rev-parse --short HEAD) (outputs)"
echo "== log"; git log --oneline -n 5
echo "== left"; git status --short || true
