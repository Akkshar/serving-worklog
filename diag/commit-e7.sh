#!/usr/bin/env bash
# Commit the E7 dataset (PROTOCOL v1.6: runs/order-e7-fit.txt, then runs/order-e7-points.txt) to the LOCAL
# ~/serving-worklog repo: local commits only, no push, no tag, no attribution lines; there is no remote. Drafted
# 2026-12-11 04:2x after E7 ended; it runs only with the user's OK. Stops at the first surprise. Commits:
#   1. data/raw: every folder the two E7 orders produced, unedited, VALID and INVALID (an INVALID fit probe is data:
#      the fit rule reads it). Each must be an E7 run on HEAD's harness; each order line's attempts must follow
#      run-order.ps1's rule (at most two, none after a VALID one); each timed line must have one VALID run; and the
#      points order regenerated from data/raw must equal the one that ran;
#   2. the tooling: runs/order-e7-points.txt, diag/start-e7.ps1, diag/wait-idle-e7.ps1, the preview hashes
#      diag/e7-preview.sha256, this script, and analysis/collect.py's guard for runs that never served (2026-12-11;
#      pinned below by sha256, as is HEAD's copy it replaces);
#   3. analysis/run.sh on the then clean tree, and its outputs (data/derived) with docs/step0-log.md. Every output
#      must match the preview hashes, and only the files in EXPECT_CHANGED / EXPECT_NEW may differ from HEAD.
# It refuses while any non-E7 folder is new in data/raw, while a server runs in WSL, and while a change outside
# data/raw is pending in the repo.
# Git identity comes from GIT_AUTHOR_* / GIT_COMMITTER_* env vars.
# Usage (from PowerShell):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e7.sh
set -euo pipefail
export LC_COLLATE=C   # sorted lists below compare as plain bytes
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
HEAD0=36856a3    # E6's outputs commit; bench/ there = 015eb89's (PROTOCOL v1.6), which E7 ran on
COLLECT_OLD=55880a4952e55e4c89ba51bb36d53b9b4263bfc3e062b136ccf85e7bf580b185   # HEAD0's analysis/collect.py
COLLECT_NEW=54ed5969accd3102ceaecdb685747787cc87e5aff43ce3775c6b1b6e01351dd6   # with the no-points guard
POINTS_SHA=f74f050761932e0f7ddf9ee02f8d2028816183787738255185fb8438615af53f    # start-e7.ps1 logged f74f0507 at 02:42
# outputs that must differ from HEAD after run.sh (besides MANIFEST.json), and the new ones; from the preview
EXPECT_CHANGED="data/derived/points.csv data/derived/runs.csv"
EXPECT_NEW="data/derived/e7-attempts.csv data/derived/e7-configs.csv data/derived/e7-points.csv data/derived/e7.md"
# DRY_PREVIEW: for a dry run on a clone under another HOME only (model-bytes.json records the ~/models path)
PV="${DRY_PREVIEW:-$W/diag/e7-preview.sha256}"
PY="$R/.venv-vllm/bin/python"

cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in $HEAD0*) ;; *) echo "HEAD is not $HEAD0; stopping"; exit 4;; esac
! pgrep -f 'vllm serve|sglang.launch_server|nsys profile' >/dev/null || { echo "a server or nsys is running in WSL; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
[ -z "$(git status --porcelain --untracked-files=all -- . ':!data/raw')" ] || { echo "changes outside data/raw; stopping"; exit 7; }
git diff --quiet -- data/raw || { echo "a tracked data/raw file changed; stopping"; exit 8; }
# the workspace's harness and analysis code are HEAD's (collect.py: HEAD's = the pinned old copy, the workspace's =
# the pinned fix), so run.sh's mirror step changes nothing once commit 2 is in
for f in "$W"/bench/*.py "$W"/bench/*.sh; do cmp -s "$f" "bench/$(basename "$f")" || { echo "bench/$(basename "$f") differs from the workspace; stopping"; exit 9; }; done
cmp -s "$W/run.ps1" win/run.ps1 && cmp -s "$W/run-order.ps1" win/run-order.ps1 || { echo "win scripts differ; stopping"; exit 9; }
for f in "$W"/analysis/*.py "$W"/analysis/*.sh; do b=$(basename "$f"); [ "$b" = collect.py ] && continue
  cmp -s "$f" "analysis/$b" || { echo "analysis/$b differs from the workspace; stopping"; exit 9; }; done
for f in analysis/*.py analysis/*.sh; do [ -f "$W/$f" ] || { echo "$f has no workspace copy; stopping"; exit 9; }; done
[ "$(sha256sum < analysis/collect.py | cut -d' ' -f1)" = "$COLLECT_OLD" ] || { echo "HEAD's analysis/collect.py isn't the pinned old copy; stopping"; exit 9; }
[ "$(sha256sum < "$W/analysis/collect.py" | cut -d' ' -f1)" = "$COLLECT_NEW" ] || { echo "the workspace's collect.py isn't the pinned fix; stopping"; exit 9; }
cmp -s "$W/runs/order-e7-fit.txt" runs/order-e7-fit.txt || { echo "the workspace's runs/order-e7-fit.txt differs from the committed one; stopping"; exit 9; }
[ "$(sha256sum < "$W/runs/order-e7-points.txt" | cut -d' ' -f1)" = "$POINTS_SHA" ] || { echo "runs/order-e7-points.txt isn't the one that ran; stopping"; exit 9; }
[ -f "$PV" ] || { echo "$PV missing; stopping"; exit 9; }
for f in runs/order-e7-points.txt diag/start-e7.ps1 diag/wait-idle-e7.ps1 diag/e7-preview.sha256 diag/commit-e7.sh; do
  [ -f "$W/$f" ] || { echo "$W/$f missing; stopping"; exit 9; }
  [ ! -e "$f" ] || { echo "$f is already in the repo; stopping"; exit 9; }
done

# --- 1. E7's raw data
mapfile -t new < <(git status --porcelain -- data/raw | sed -n 's|^?? data/raw/\([^/]*\)/$|\1|p' | sort)
[ "$(git status --porcelain -- data/raw | wc -l)" = "${#new[@]}" ] || { echo "data/raw has changes other than new folders; stopping"; exit 8; }
[ "${#new[@]}" -gt 0 ] || { echo "no new data/raw folders; stopping"; exit 8; }
for d in "${new[@]}"; do
  [[ "$d" =~ ^[0-9]{8}T[0-9]{6}Z-(vllm|sglang)-M4-W[13]-E7-.+-r[123]$ ]] || { echo "new folder $d isn't an E7 run; stopping"; exit 8; }
done
MSG1=$(mktemp)
python3 - "$HEAD0" "$MSG1" "$W/runs/order-e7-points.txt" "${new[@]}" <<'PY' || { echo "E7 run checks failed; stopping"; exit 8; }
import datetime, hashlib, json, os, re, subprocess, sys
head, msg, points_order, folders = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
def read_order(path):
    out = []
    for line in open(path):
        f = line.split("#")[0].split()
        if f:
            rep, stack, model, wl, c, ek = f
            assert model == "M4" and ek.startswith("E7:"), line
            out.append((int(rep), stack, wl, int(c), ek[3:]))
    return out
fit, pts = read_order("runs/order-e7-fit.txt"), read_order(points_order)
assert len(fit) == 14 and len(set(fit)) == 14, "runs/order-e7-fit.txt isn't 14 distinct probes"
assert len(set(pts)) == len(pts) and not set(pts) & set(fit), "runs/order-e7-points.txt repeats a line"
att = {k: [] for k in fit + pts}
lines, problems = [], []
for d in folders:   # sorted by name, so by start time
    p = "data/raw/" + d
    ist = (datetime.datetime.strptime(d[:16], "%Y%m%dT%H%M%SZ") + datetime.timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M")
    if not os.path.exists(p + "/run.json"):
        files = sorted(os.listdir(p))
        if files != ["win-gpu-mem.csv", "win.json"]:
            problems.append(f"{d}: no run.json and unexpected files {files}"); continue
        lines.append(f"- {ist} IST: cooldown-gate stop, nothing measured (win.json and win-gpu-mem.csv only)"); continue
    r = json.load(open(p + "/run.json"))
    m = re.fullmatch(r"\d{8}T\d{6}Z-(vllm|sglang)-(M4)-(W1|W3)-(E7)-(.+)-r([123])", d)
    if not m or (r["stack"], r["model"], r["workload"], r["experiment"], r["knob"]) != m.groups()[:5]:
        problems.append(f"{d}: run.json doesn't match the folder name"); continue
    a = r["sweep_args"]
    if "--rate" in a or r.get("test") or "--concurrency" not in a:
        problems.append(f"{d}: not a closed-loop dataset run"); continue
    c = int(a[a.index("--concurrency") + 1])
    for f, s in r["harness_sha256"].items():
        g = subprocess.run(["git", "show", f"{head}:{f if '/' in f else 'bench/' + f}"], capture_output=True)
        if g.returncode or hashlib.sha256(g.stdout).hexdigest() != s:
            problems.append(f"{d}: harness file {f} isn't {head}'s")
    key = (int(m.group(6)), r["stack"], r["workload"], c, r["knob"])
    if key not in att:
        problems.append(f"{d}: {key} isn't a line of either E7 order"); continue
    v = r["validity"]
    att[key].append((d, bool(v["valid"])))
    sp = v.get("spill") or {}
    what = f"{r['stack']} {r['workload']} c = {c}, {r['knob']}, r{m.group(6)}"
    if v["valid"]:
        lines.append(f"- {ist} IST: {what}: VALID, Dedicated peak {sp['dedicated_max_measured_mib']:,} MiB")
    elif not os.path.exists(p + "/requests.jsonl"):
        lines.append(f"- {ist} IST: {what}: INVALID, the server never became ready")
    else:
        bad = [k for k, ok in v["conditions"].items() if not ok]
        mib = lambda k: f"{sp[k]:,} MiB" if sp.get(k) is not None else "not recorded"
        lines.append(f"- {ist} IST: {what}: INVALID on {', '.join(bad)}, Dedicated peak "
                     f"{mib('dedicated_max_measured_mib')}, Shared at warm-up end {mib('shared_at_warmup_end_mib')}")
for key, a in att.items():
    if not a: problems.append(f"order line {key} has no run")
    if len(a) > 2: problems.append(f"order line {key} has {len(a)} runs (run-order.ps1 makes at most 2)")
    if any(ok for _, ok in a[:-1]): problems.append(f"order line {key} has a run after a VALID one")
    if not key[4].startswith("fit-") and not a[-1][1]: problems.append(f"timed line {key} has no VALID run")
if problems:
    print("\n".join("   " + x for x in problems)); sys.exit(1)
n_valid = sum(ok for a in att.values() for _, ok in a)
with open(msg, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"   {len(folders)} folders: {n_valid} VALID, {sum(len(a) for a in att.values()) - n_valid} INVALID, "
      f"{sum('gate stop' in l for l in lines)} gate stops; {len(fit)} fit lines and {len(pts)} points lines, each by run-order's rule")
PY
( "$PY" bench/make_order_e7.py --stage points --analysis "$W/analysis" | cmp -s - "$W/runs/order-e7-points.txt" ) || {
  echo "runs/order-e7-points.txt regenerated from data/raw differs from the one that ran; stopping"; exit 8; }
echo "== data/raw: E7 checks pass; the points order regenerates byte-identical"
git add -- "${new[@]/#/data/raw/}"
git diff --cached --stat | tail -1
{ cat <<'EOF'
Add E7's raw data: does the 8B fit? 37 runs, 21 VALID

data/raw gains the folders that runs/order-e7-fit.txt and runs/order-e7-points.txt (PROTOCOL v1.6) produced,
unedited: 22 fit-probe runs (7 configurations on each stack, an INVALID probe re-run once), 3 confirming-probe
runs and the 12 timed runs. An INVALID fit probe is data, not a failed run: the fit rule in analysis/e7.py reads it. The
four fit-default runs never served, so they hold run.json, server.log, telemetry.csv, win.json and win-gpu-mem.csv
only. The harness is 015eb89's (each run.json's harness_sha256), driver 621.47, WSL at 6 GB, as for E4 to E6.

The runs, in IST:
EOF
  cat "$MSG1"
  cat <<'EOF'

The idle watcher (diag/wait-idle-e7.ps1) started diag/start-e7.ps1 at 2026-12-11 01:13 IST, after E6's commit.
start-e7.ps1 ran the fit order, wrote runs/order-e7-points.txt with bench/make_order_e7.py --stage points from the
probes' data at 02:42 (sha256 f74f0507..., next commit), then ran it. No choice was made by hand: the order
regenerated from this data/raw at commit time is byte-identical.
EOF
} | git commit -q -F -
rm -f "$MSG1"
echo "== committed $(git rev-parse --short HEAD) (raw data)"

# --- 2. tooling
cp -p "$W/runs/order-e7-points.txt" runs/
cp -p "$W/diag/start-e7.ps1" "$W/diag/wait-idle-e7.ps1" "$W/diag/commit-e7.sh" diag/
cp -p "$PV" diag/e7-preview.sha256
cp -p "$W/analysis/collect.py" analysis/collect.py
[ "$(sha256sum < analysis/collect.py | cut -d' ' -f1)" = "$COLLECT_NEW" ] || { echo "collect.py changed since the precheck; stopping"; exit 9; }
git add -- runs/order-e7-points.txt diag/start-e7.ps1 diag/wait-idle-e7.ps1 diag/e7-preview.sha256 diag/commit-e7.sh analysis/collect.py
git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ] || { echo "unstaged or untracked files after staging commit 2; stopping"; exit 7; }
git diff --cached --stat | tail -1
git commit -q -F - <<'EOF'
E7's points order, launcher, idle watcher and preview hashes; collect.py skips runs that never served

- runs/order-e7-points.txt: the two confirming probes and the 12 timed runs, written by bench/make_order_e7.py
  --stage points from the fit probes' data (2026-12-11 02:42 IST) and run as written. Regenerated from data/raw at
  commit time, it is byte-identical.
- diag/start-e7.ps1: runs the fit order, writes the points order, then runs it, calling run-order.ps1 again after a
  cooldown-gate refusal (run with -MaxRelaunch 10), and logs the E7 cells VALID before and after.
- diag/wait-idle-e7.ps1: starts start-e7.ps1 once E6's launcher log says done with its 8 cells VALID and the laptop
  has been idle for a set time: CPU below a threshold, GPU at or below 50 C with nothing on it, AC power, Steam
  closed, drive C: with 10 GB free, Windows Search stopped. It only decides when to start; the cooldown gate and
  the bench files still do every check.
- diag/e7-preview.sha256: the hashes of the analysis outputs from a preview on this commit's analysis code and the
  repo's data/raw, which the next commit must match.
- diag/commit-e7.sh makes these commits.
- analysis/collect.py: a run without requests.jsonl gets no points.csv rows; runs.csv still lists it, with its
  failed conditions. E7's four fit-default probes are the first runs in data/raw whose server never became ready,
  and collect.py stopped on them (FileNotFoundError in bench/points.py). Every earlier run has a requests.jsonl, so
  no existing row changes (checked in the preview). Analysis plumbing: no rule or number changes.
EOF
echo "== committed $(git rev-parse --short HEAD) (tooling)"

# --- 3. run.sh on the clean tree, then its outputs
bash "$W/analysis/run.sh"
sha256sum -c --quiet diag/e7-preview.sha256 || { echo "outputs differ from the preview; stopping before commit 3"; exit 10; }
echo "== every output matches the preview ($(wc -l < diag/e7-preview.sha256) files)"
python3 - <<'PY'
import json, pathlib, subprocess, sys
R = pathlib.Path.home() / "serving-worklog"
m = json.loads((R / "data/derived/MANIFEST.json").read_text())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if m["repo_head"] != head or m["repo_dirty_outside_derived"]:
    sys.exit(f"MANIFEST: head {m['repo_head'][:7]} (HEAD {head[:7]}), dirty {m['repo_dirty_outside_derived']}; stopping")
print("== MANIFEST: clean tree at", head[:7])
PY
[ -z "$(git status --porcelain -- analysis)" ] || { echo "run.sh changed analysis/ (the workspace copy moved?); stopping"; exit 11; }
[ -z "$(git status --porcelain -- docs/img)" ] || { echo "a chart changed (E7 makes tables only); stopping"; exit 11; }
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
Build E7's tables: does the 8B fit?

Built by analysis/run.sh on a clean tree; every output is byte-identical to diag/e7-preview.sha256, and
data/derived/MANIFEST.json records the commit and every script, table and image hash. New: e7-attempts.csv,
e7-configs.csv, e7-points.csv and e7.md (analysis/e7.py; tables only, no charts). runs.csv gains the 37 E7 run
folders and points.csv the 33 runs that served (the previous commit's collect.py guard); no existing row changes.
Every chart and every E0 to E6 output not named here is byte-identical to the previous commit.

What e7.md shows (Qwen3-8B-AWQ, M4, under WSL2 on the 8 GB card; KV size N = 4,224 tokens unless named):
- default doesn't start on either stack, with the memory errors step 0 saw. With the KV size set (kv) both start
  and spill (vLLM Dedicated 8,001 MiB; SGLang 7,876 MiB with 226 MiB in shared memory), and so does kv-chunk.
- kv-trim, the first configuration in the pre-registered order that fits, is chosen on both stacks: vLLM adds
  --max-cudagraph-capture-size 8 (measured peak 7,467 MiB), SGLang --disable-prefill-cuda-graph (7,573 MiB).
  Reported, not chosen: kv-nograph fits on both stacks; kv-chunk-trim and kv-chunk-nograph fit on SGLang and are
  marginal on vLLM (one spill, then one fit).
- KV left over: vLLM's estimate is 6,592 tokens, and its confirming probe at 6,592 peaked at 7,801 MiB in both
  attempts, 1 MiB over the 7,800 limit, so 4,224 is the measured figure. SGLang's probe at 5,824 tokens (estimate
  5,838) fit, at 7,789 MiB.
- At kv-trim, 3 repeats each: W3 at c = 1 decodes at 61.5 (vLLM) and 64.1 (SGLang) tok/s, 83.7 to 88.6 % of the
  roofline; W1 at c = 4 gives 217.2 and 227.0 output tok/s. No vLLM-SGLang difference is clear by section 8's rule
  (more than 10 % with the ranges apart).
- M2's E1 and E2 medians sit beside them as context only: a different model, run on driver 592.00 and Windows
  build 26200.
docs/step0-log.md is brought up to date.
EOF
echo "== committed $(git rev-parse --short HEAD) (outputs)"
echo "== log"; git log --oneline -n 5
echo "== left"; git status --short || true
