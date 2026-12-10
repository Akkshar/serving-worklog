#!/usr/bin/env bash
# Pre-register E6 (where time goes) as PROTOCOL v1.5 in the LOCAL ~/serving-worklog repo: one commit plus the tag
# protocol-v1.5, before any E6 data exists (local only, no push; there is no remote; no attribution lines). Run only
# with the user's go-ahead for this commit.
# What it commits:
#   - PROTOCOL.md: the status line, section 6's E6 row, and the v1.5 entry at the end of section 13, from
#     e6/PROTOCOL-v1.4-draft.md ("Proposed text for PROTOCOL"), dated DATE; step 0's nsys-in-WSL2 item marked settled
#     (the summary at the top and section 11's item 5); README.md's status line;
#   - E6's harness drafts (e6/harness/): bench/run.sh, bench/servers.sh, win/run.ps1, win/run-order.ps1 and
#     analysis/run.sh, and the new bench/e6_trigger.py, bench/make_order_e6.py, diag/test-e6.ps1 and
#     diag/check-e6-test.py; bench/e6_extract.py (= e6/extract.py) and analysis/e6.py (= e6/e6.py);
#   - runs/order-e6.txt, checked here: make_order_e6.py must write it byte for byte;
#   - this script and docs/step0-log.md.
# The live bench/run.sh, bench/servers.sh, run.ps1, run-order.ps1 and analysis/run.sh are E7's drafts: E6's plus E7's
# lines, installed on 2026-12-10 for E7's plumbing test. E7's lines go in with v1.6 (diag/commit-e7-prereg.sh), so
# both commits come before the E6 dataset and every dataset run starts from a clean tree. Until then the repo's copies
# of those files are E6's drafts, and bench/make_order_e7.py stays untracked.
# Checks: E6's drafts were made from HEAD's files (e6/harness/BASE.sha256), and E7's drafts were made from them
# (e7/harness/BASE.sha256); every M1/M2 server command, and every refusal, for no knob and all 10 E4/E5 knobs, is
# HEAD's with E6_PROFILE unset or empty; analysis/ changes only by run.sh's E6 lines and the new e6.py, so no E0-E5
# table can change; the committed files carry no DRAFT label and no CRLF.
# Stops if HEAD isn't a4a189d, the tag exists, the tree holds anything but the installed E6/E7 harness and the E4
# re-run's untracked folders, E6 data or its order already exist in the repo, or a check fails.
# Env: DATE (YYYY-MM-DD, required); REPO (default ~/serving-worklog; the dry run gives a clone); NO_TAG=1 (dry run).
# Usage (from PowerShell; the git identity as for commit-mi300x-prereg.sh):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" DATE=<yyyy-mm-dd> bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e6-prereg.sh
set -euo pipefail
VER=1.5
R="${REPO:-$HOME/serving-worklog}"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU; H="$W/e6/harness"
[[ "${DATE:-}" =~ ^2026-12-[0-9]{2}$ ]] || { echo "give DATE=2026-12-DD (the commit's date, for PROTOCOL.md)"; exit 2; }
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || [ "$R" != "$HOME/serving-worklog" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in a4a189d*) ;; *) echo "HEAD is not the v1.4 commit a4a189d; stopping"; exit 4;; esac
git rev-parse -q --verify "refs/tags/protocol-v$VER" > /dev/null && { echo "tag protocol-v$VER exists; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
# allowed: the installed E6/E7 harness as bench/sync.sh mirrored it, and the E4 chunk-4096 re-run's own folders
# (untracked until their data commit, never added here)
ALLOWED=" M bench/run.sh| M bench/servers.sh| M win/run-order.ps1| M win/run.ps1|?? bench/e6_extract.py|"
ALLOWED+="?? bench/e6_trigger.py|?? bench/make_order_e6.py|?? bench/make_order_e7.py"
st="$(git status --porcelain --untracked-files=normal | grep -vE '^\?\? data/raw/[0-9TZ]+-vllm-M2-W1-E4-chunk-4096-r[13]/$' || true)"
while IFS= read -r l; do
  [ -z "$l" ] || [[ "|$ALLOWED|" == *"|$l|"* ]] || { echo "unexpected repo state: '$l'; stopping"; exit 7; }
done <<< "$st"
! ls -d data/raw/*-E6-* > /dev/null 2>&1 || { echo "data/raw holds an E6 run before pre-registration; stopping"; exit 8; }
[ ! -e runs/order-e6.txt ] || { echo "runs/order-e6.txt exists; stopping"; exit 8; }
D="$W/e6/PROTOCOL-v1.4-draft.md"
grep -q '^### v1.5 (draft 2026-12-07): E6 fixed before its data' "$D" || { echo "the draft's section 13 entry isn't where expected; stopping"; exit 8; }

# ---- the drafts' provenance: made from HEAD's files, and the base E7's drafts were made from ------------------------
while read -r h f; do
  f=${f#\*}; case $f in run.ps1|run-order.ps1) g=win/$f;; *) g=$f;; esac
  [ "$(git show "HEAD:$g" | sha256sum | cut -d' ' -f1)" = "$h" ] || { echo "e6/harness/BASE.sha256: $g isn't HEAD's; stopping"; exit 9; }
done < "$H/BASE.sha256"
while read -r h f; do
  f=${f#\*}
  if [ "$f" = analysis/common.py ]; then got="$(git show HEAD:analysis/common.py | sha256sum | cut -d' ' -f1)"
  else got="$(sha256sum < "$H/$f" | cut -d' ' -f1)"; fi
  [ "$got" = "$h" ] || { echo "e7/harness/BASE.sha256: $f isn't E6's draft (or HEAD's common.py); stopping"; exit 9; }
done < "$W/e7/harness/BASE.sha256"
echo "== E6's drafts were made from HEAD's files; E7's drafts were made from E6's"

# ---- the live new files equal the drafts ---------------------------------------------------------------------------
for f in bench/e6_trigger.py bench/make_order_e6.py diag/test-e6.ps1 diag/check-e6-test.py; do
  cmp -s "$H/$f" "$W/$f" || { echo "$f: the live copy differs from e6/harness/$f; stopping"; exit 9; }
done
cmp -s "$W/e6/extract.py" "$W/bench/e6_extract.py" || { echo "bench/e6_extract.py differs from e6/extract.py; stopping"; exit 9; }
cmp -s "$W/e6/e6.py" "$W/analysis/e6.py" || { echo "analysis/e6.py differs from e6/e6.py; stopping"; exit 9; }

# ---- copy -----------------------------------------------------------------------------------------------------------
t="$(mktemp -d)"; trap 'rm -rf "$t"' EXIT
git show HEAD:bench/servers.sh > "$t/servers-head.sh"
cp -p "$H/bench/run.sh" "$H/bench/servers.sh" "$H/bench/e6_trigger.py" "$H/bench/make_order_e6.py" bench/
cp -p "$W/e6/extract.py" bench/e6_extract.py
cp -p "$H/run.ps1" win/run.ps1
cp -p "$H/run-order.ps1" win/run-order.ps1
cp -p "$H/analysis/run.sh" analysis/run.sh
cp -p "$W/e6/e6.py" analysis/e6.py
mkdir -p diag runs docs
cp -p "$H/diag/test-e6.ps1" "$H/diag/check-e6-test.py" diag/
cp -p "$W/diag/commit-e6-prereg.sh" diag/
cp -p "$W/runs/order-e6.txt" runs/order-e6.txt
chmod +x bench/*.sh bench/*.py   # as bench/sync.sh leaves them
FILES="bench/run.sh bench/servers.sh bench/e6_trigger.py bench/make_order_e6.py bench/e6_extract.py win/run.ps1
  win/run-order.ps1 analysis/run.sh analysis/e6.py diag/test-e6.ps1 diag/check-e6-test.py diag/commit-e6-prereg.sh
  runs/order-e6.txt"
CR="$(grep -lI $'\r' $FILES || true)"
[ -z "$CR" ] || { echo "CRLF in: $CR; stopping"; exit 9; }
DR="$(grep -lE 'DRAFT|v1\.5 draft' $FILES | grep -v '^diag/commit-e6-prereg.sh$' || true)"
[ -z "$DR" ] || { echo "a draft label is left in: $DR; stopping"; exit 9; }

# ---- server commands (TRACE_DIR fixed, as run.sh sets it for an E6 run): HEAD's for every stack x model x knob, with E6_PROFILE unset or empty ------------------------
cmds() { ( unset SERVER_EXTRA E6_PROFILE; export TRACE_DIR=/e6-check/traces; [ "$5" = empty ] && export E6_PROFILE=; source "$1"
           server_cmd "$2" "$3" 8000 ${4:+"$4"} 2>&1 && printf '%s\n' "${CMD[@]}"; echo "rc=$?" ) }
KNOBS="$(source bench/servers.sh; echo "$E4E5_KNOBS")"
[ "$(echo $KNOBS | wc -w)" = 10 ] || { echo "expected 10 E4/E5 knobs, got: $KNOBS"; exit 10; }
n=0
for s in vllm sglang; do for m in M1 M2; do for k in "" $KNOBS; do for e in unset empty; do
  [ "$(cmds "$t/servers-head.sh" $s $m "$k" unset)" = "$(cmds bench/servers.sh $s $m "$k" $e)" ] \
    || { echo "server command for $s $m ${k:-no knob} (E6_PROFILE $e) differs from HEAD's; stopping"; exit 10; }
  n=$((n + 1))
done; done; done; done
echo "== server commands and refusals = HEAD's: $n cases (2 stacks x 2 models x 11 knob args x E6_PROFILE unset/empty)"

# ---- analysis: only run.sh's E6 lines and the new e6.py ----------------------------------------------------------
[ "$(git diff --numstat -- analysis | cut -f1,2,3 | tr '\t' ' ')" = "3 0 analysis/run.sh" ] \
  || { echo "analysis/: not the expected change (run.sh +3):"; git diff --stat -- analysis; exit 11; }
echo "== analysis/: run.sh +3 lines (runs e6.py when an E6 run exists) and the new e6.py; E0-E5's scripts unchanged"

# ---- the order: make_order_e6.py (reads the plumbing test's runs in ~/serving-worklog/data/test for its estimate)
python3 -I bench/make_order_e6.py > "$t/order-e6.txt"
cmp -s "$t/order-e6.txt" runs/order-e6.txt || { echo "make_order_e6.py does not reproduce runs/order-e6.txt:"; diff "$t/order-e6.txt" runs/order-e6.txt | head; exit 12; }
echo "== make_order_e6.py reproduces runs/order-e6.txt ($(grep -vc '^#' runs/order-e6.txt) run lines)"

# ---- PROTOCOL.md and README.md -------------------------------------------------------------------------------------
python3 -I - "$D" "$VER" "$DATE" <<'EOF'
import pathlib, re, sys
draft, ver, date = pathlib.Path(sys.argv[1]).read_text().replace("\r\n", "\n"), sys.argv[2], sys.argv[3]
text = draft[draft.index("## Proposed text for PROTOCOL\n"):draft.index("\n## Files\n")]
row = [l[2:] for l in text.splitlines() if l.startswith("> | E6 |")]
assert len(row) == 1, "the draft's E6 row"
head = "### v1.5 (draft 2026-12-07): E6 fixed before its data: capture, window, steps, categories and measures"
entry = text[text.index(head):].rstrip() + "\n"
entry = entry.replace(head, f"### v{ver} ({date}): E6 fixed before its data: capture, window, steps, categories and measures")
assert "draft 2026" not in entry and "<date>" not in entry and "DRAFT" not in entry
assert not re.search(r"\byou\b|\byour\b", entry), "the entry speaks to 'you'"

p = pathlib.Path("PROTOCOL.md"); s = p.read_text()
old = "**Status: v1.4, 2026-12-09**"
assert s.count(old) == 1, "PROTOCOL.md's v1.4 status line not found"
s = s.replace(old, f"**Status: v{ver}, {date}**")
c4 = "v1.4 fixes part 2, the same study on one MI300X (section 10), before any of its data; see section 13."
assert s.count(c4) == 1, "the status line's v1.4 clause"
s = s.replace(c4, "v1.4 fixes part 2, the same study on one MI300X (section 10), before any of its data; v1.5 fixes E6's "
              "design (capture, window, steps, categories and measures) before any of its data; see section 13.")
for a, b in (("- Step 0 is complete except nsys in WSL2 (E6, the one item still marked *(verify)*).",
              "- Step 0 is complete. Its last *(verify)* item, nsys in WSL2, was settled by E6's plumbing test on "
              "2026-12-10 (v1.5, section 13)."),
             ("5. ✅ 2026-12-02: *(verify)* items settled, except nsys in WSL2. Settling that needs the Nsight Systems "
              "Linux CLI installed in WSL, a download that needs an OK before E6.",
              "5. ✅ 2026-12-02: *(verify)* items settled, except nsys in WSL2. ✅ 2026-12-10: nsys 2026.6.1 (downloaded "
              "2026-12-09 with the user's OK) traced both stacks in WSL2 in E6's plumbing test (v1.5, section 13).")):
    assert s.count(a) == 1, a[:50]
    s = s.replace(a, b)
rows = [l for l in s.splitlines() if l.startswith("| E6 |")]
assert len(rows) == 1 and "verify it works in WSL2" in rows[0], "section 6's v1 E6 row"
s = s.replace(rows[0] + "\n", row[0] + "\n")
assert s.index("## 13. Changes after v1") > s.index("## 12.") and "### v1.4 (2026-12-09)" in s
s = s.rstrip("\n") + "\n\n" + entry
p.write_text(s)

r = pathlib.Path("README.md"); t = r.read_text()
old = ("**Status: measurement protocol v1.4** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2\n"
       "only how E1's roofline counts weight bytes, v1.3 fixes E4's and E5's knobs, order and analysis rules before their\n"
       "data and records the environment changes found on 2026-12-07, v1.4 fixes part 2 (the same study on one MI300X)\n"
       "before any of its data; see `PROTOCOL.md` section 13).")
new = (f"**Status: measurement protocol v{ver}** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2\n"
       "only how E1's roofline counts weight bytes, v1.3 fixes E4's and E5's knobs, order and analysis rules before their\n"
       "data and records the environment changes found on 2026-12-07, v1.4 fixes part 2 (the same study on one MI300X)\n"
       f"before any of its data, v{ver} fixes E6 (where a step's time goes, from traces) before any of its data; see\n"
       "`PROTOCOL.md` section 13).")
assert t.count(old) == 1, "README status line not found"
r.write_text(t.replace(old, new))
print(f"== PROTOCOL.md: status v{ver}, section 6's E6 row, the v{ver} entry ({entry.count(chr(10))} lines); README status")
EOF

cp -p "$W/step0-log.md" docs/step0-log.md
git add -- PROTOCOL.md README.md $FILES docs/step0-log.md
echo "== staged"; git diff --cached --stat | tail -3
left="$(git status --porcelain --untracked-files=normal | grep -v '^[AM]  ' \
  | grep -vE '^\?\? data/raw/[0-9TZ]+-vllm-M2-W1-E4-chunk-4096-r[13]/$' | grep -v '^?? bench/make_order_e7.py$' || true)"
[ -z "$left" ] || { echo "something left unstaged:"; echo "$left"; exit 13; }
git commit -q -F - <<EOF
PROTOCOL v$VER: pre-register E6 (where time goes)

E6 is fixed here, before any of its data exists (PROTOCOL section 6's E6 row, and the v$VER
entry in section 13).

- Cells: M2 x W1 at default, closed loop at c = 1 and c = 16, both stacks, each traced with
  Nsight Systems 2026.6.1 twice: node level (kernel time shares) and graph level (step timing).
  One trace per cell, 8 runs (runs/order-e6.txt, about 0.4 h plus rest steps).
- A capture is 1,024 forward steps, started once 25 % of the point's requests are in. The step
  marker is the sampled-token device-to-host copy on a stream that runs no kernels.
- Measures: kernel time shares (attention, GEMM, sampling, other), step time, GPU busy and
  idle, the gap before each step, and tracing's cost against the same run's untraced requests.
- Checks: the step count, the c = 1 prefill spacing, and vLLM's NVTX labels. Two were changed
  by the user's decision after the plumbing test: vLLM's zero-token iterations are left out,
  and the c = 1 check finds prefill steps at 4 x the median busy time.
- Fallback: each server's torch profiler, if nsys can't trace a stack.

Plumbing test (diag/test-e6.ps1, data/test, not data): 10 -Test runs, all VALID. It fixed the
step marker and the kernel name patterns; with the two check changes all 10 traces pass every
check (diag/check-e6-test.py, analysis/e6.py).

The harness files are E6's drafts. Every M1/M2 server command and refusal is HEAD's when E6
isn't tracing ($n cases), and analysis/ changes only by run.sh's E6 lines and the new e6.py.
E7's harness lines, installed for its own plumbing test, go in with v1.6.
EOF
[ "${NO_TAG:-0}" = 1 ] || git tag "protocol-v$VER"
echo "== committed $(git rev-parse --short HEAD)$([ "${NO_TAG:-0}" = 1 ] || echo ", tagged protocol-v$VER")"
git log --oneline -n 2; git status --short | head -8 || true
