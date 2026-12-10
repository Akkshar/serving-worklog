#!/usr/bin/env bash
# Pre-register E7 (does an 8B model fit?) as PROTOCOL v1.6 in the LOCAL ~/serving-worklog repo: one commit plus the
# tag protocol-v1.6, right after v1.5 (diag/commit-e6-prereg.sh) and before any E6 or E7 data exists (local only, no
# push; there is no remote; no attribution lines). Run only with the user's go-ahead for this commit.
# What it commits:
#   - PROTOCOL.md: the status line, section 2's note on Qwen3-8B-AWQ (model M4), section 6's E7 row, and the v1.6
#     entry at the end of section 13, from e7/PROTOCOL-v1.6-draft.md ("Proposed text for PROTOCOL"), dated DATE;
#     README.md's status line;
#   - E7's harness drafts (e7/harness/, E6's drafts plus E7's lines; the live files since 2026-12-10 04:16):
#     bench/run.sh, bench/servers.sh, win/run.ps1, win/run-order.ps1, analysis/run.sh, analysis/common.py, and the new
#     bench/make_order_e7.py, diag/test-e7.ps1 and diag/check-e7-test.py; analysis/e7.py (= e7/e7.py);
#   - runs/order-e7-fit.txt, checked here: make_order_e7.py --stage fit must write it byte for byte (the second order
#     file, the confirming probes and timed runs, is written from the probes' data after they run);
#   - this script and docs/step0-log.md.
# After it, the repo's harness and analysis equal the live workspace files, so the E6 and E7 datasets run from a
# clean tree.
# Checks: HEAD is v1.5, and E7's drafts were made from HEAD's files (e7/harness/BASE.sha256); the live files equal the
# drafts; every M1/M2 server command and refusal, for no knob and all 10 E4/E5 knobs, with E6_PROFILE unset, empty,
# node, graph and torch, is HEAD's; every M4 probe in the order gives a command; HEAD's analysis and the new one write
# byte-identical E0-E5 tables; the committed files carry no DRAFT label and no CRLF.
# Stops if HEAD isn't v1.5's commit, the tag exists, the tree holds anything but E7's harness and the E4 re-run's
# untracked folders, E7 data or its order already exist in the repo, or a check fails.
# Env: DATE (YYYY-MM-DD, required); REPO (default ~/serving-worklog; the dry run gives a clone); NO_TAG=1 (dry run).
# Usage (from PowerShell; the git identity as for commit-e6-prereg.sh):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" DATE=<yyyy-mm-dd> bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-e7-prereg.sh
set -euo pipefail
VER=1.6
R="${REPO:-$HOME/serving-worklog}"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU; H="$W/e7/harness"
PY="$HOME/serving-worklog/.venv-vllm/bin/python"
[[ "${DATE:-}" =~ ^2026-12-[0-9]{2}$ ]] || { echo "give DATE=2026-12-DD (the commit's date, for PROTOCOL.md)"; exit 2; }
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || [ "$R" != "$HOME/serving-worklog" ] || { echo "repo has a remote; stopping"; exit 3; }
[ "$(git log -1 --format=%s)" = "PROTOCOL v1.5: pre-register E6 (where time goes)" ] \
  && case "$(git rev-parse HEAD^)" in a4a189d*) true;; *) false;; esac \
  || { echo "HEAD is not v1.5's commit (on a4a189d); stopping"; exit 4; }
if [ "${NO_TAG:-0}" != 1 ]; then
  [ "$(git rev-parse -q --verify 'refs/tags/protocol-v1.5^{commit}' || true)" = "$(git rev-parse HEAD)" ] \
    || { echo "tag protocol-v1.5 doesn't point at HEAD; stopping"; exit 4; }
fi
git rev-parse -q --verify "refs/tags/protocol-v$VER" > /dev/null && { echo "tag protocol-v$VER exists; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
# allowed: E7's harness as bench/sync.sh would mirror it, and the E4 chunk-4096 re-run's own untracked folders
ALLOWED=" M bench/run.sh| M bench/servers.sh| M win/run-order.ps1| M win/run.ps1|?? bench/make_order_e7.py"
st="$(git status --porcelain --untracked-files=normal | grep -vE '^\?\? data/raw/[0-9TZ]+-vllm-M2-W1-E4-chunk-4096-r[13]/$' || true)"
while IFS= read -r l; do
  [ -z "$l" ] || [[ "|$ALLOWED|" == *"|$l|"* ]] || { echo "unexpected repo state: '$l'; stopping"; exit 7; }
done <<< "$st"
! ls -d data/raw/*-E7-* data/raw/*-M4-* > /dev/null 2>&1 || { echo "data/raw holds an E7 run before pre-registration; stopping"; exit 8; }
! ls runs/order-e7* > /dev/null 2>&1 || { echo "runs/ already has an E7 order; stopping"; exit 8; }
D="$W/e7/PROTOCOL-v1.6-draft.md"
grep -q '^### v1.6 (draft 2026-12-09): E7 fixed before its data' "$D" || { echo "the draft's section 13 entry isn't where expected; stopping"; exit 8; }

# ---- provenance: E7's drafts were made from what v1.5 committed; the live files are the drafts ---------------------
while read -r h f; do
  f=${f#\*}; case $f in run.ps1|run-order.ps1) g=win/$f;; *) g=$f;; esac
  [ "$(git show "HEAD:$g" | sha256sum | cut -d' ' -f1)" = "$h" ] || { echo "e7/harness/BASE.sha256: $g isn't HEAD's; stopping"; exit 9; }
done < "$H/BASE.sha256"
echo "== E7's drafts were made from HEAD's (v1.5's) files"
for f in bench/run.sh bench/servers.sh bench/make_order_e7.py run.ps1 run-order.ps1 analysis/run.sh analysis/common.py \
         diag/test-e7.ps1 diag/check-e7-test.py; do
  cmp -s "$H/$f" "$W/$f" || { echo "$f: the live copy differs from e7/harness/$f; stopping"; exit 9; }
done
cmp -s "$W/e7/e7.py" "$W/analysis/e7.py" || { echo "analysis/e7.py differs from e7/e7.py; stopping"; exit 9; }

# ---- HEAD's analysis tables, before the change (compared below) ----------------------------------------------------
t="$(mktemp -d)"; trap 'rm -rf "$t"' EXIT
ana() { mkdir -p "$t/$1"; (cd analysis && for f in weights collect e1 e2 e3 e0 e4 e5; do
  DERIVED_DIR="$t/$1" nice -n 10 "$PY" -B "$f.py" > "$t/$1-$f.log" 2>&1 || { echo "$f.py ($1) failed:"; tail -5 "$t/$1-$f.log"; exit 11; }; done); }
ana before
git show HEAD:bench/servers.sh > "$t/servers-head.sh"

# ---- copy -----------------------------------------------------------------------------------------------------------
cp -p "$H/bench/run.sh" "$H/bench/servers.sh" "$H/bench/make_order_e7.py" bench/
cp -p "$H/run.ps1" win/run.ps1
cp -p "$H/run-order.ps1" win/run-order.ps1
cp -p "$H/analysis/run.sh" "$H/analysis/common.py" analysis/
cp -p "$W/e7/e7.py" analysis/e7.py
mkdir -p diag runs docs
cp -p "$H/diag/test-e7.ps1" "$H/diag/check-e7-test.py" diag/
cp -p "$W/diag/commit-e7-prereg.sh" diag/
cp -p "$W/runs/order-e7-fit.txt" runs/order-e7-fit.txt
chmod +x bench/*.sh bench/*.py   # as bench/sync.sh leaves them
FILES="bench/run.sh bench/servers.sh bench/make_order_e7.py win/run.ps1 win/run-order.ps1 analysis/run.sh
  analysis/common.py analysis/e7.py diag/test-e7.ps1 diag/check-e7-test.py diag/commit-e7-prereg.sh runs/order-e7-fit.txt"
CR="$(grep -lI $'\r' $FILES || true)"
[ -z "$CR" ] || { echo "CRLF in: $CR; stopping"; exit 9; }
DR="$(grep -lE 'DRAFT|v1\.6 draft' $FILES | grep -v '^diag/commit-e7-prereg.sh$' || true)"
[ -z "$DR" ] || { echo "a draft label is left in: $DR; stopping"; exit 9; }

# ---- server commands (TRACE_DIR fixed, as run.sh sets it for an E6 run): M1 and M2 unchanged, every M4 probe in the order builds a command -----------------------------
cmds() { ( unset SERVER_EXTRA E6_PROFILE; export TRACE_DIR=/e6-check/traces; case "$5" in unset) ;; empty) export E6_PROFILE= ;; *) export E6_PROFILE="$5" ;; esac
           source "$1"; server_cmd "$2" "$3" 8000 ${4:+"$4"} 2>&1 && printf '%s\n' "${CMD[@]}"; echo "rc=$?" ) }
KNOBS="$(source bench/servers.sh; echo "$E4E5_KNOBS")"
[ "$(echo $KNOBS | wc -w)" = 10 ] || { echo "expected 10 E4/E5 knobs, got: $KNOBS"; exit 10; }
n=0
for s in vllm sglang; do for m in M1 M2; do for k in "" $KNOBS; do for e in unset empty node graph torch; do
  [ "$(cmds "$t/servers-head.sh" $s $m "$k" $e)" = "$(cmds bench/servers.sh $s $m "$k" $e)" ] \
    || { echo "server command for $s $m ${k:-no knob} (E6_PROFILE $e) differs from HEAD's; stopping"; exit 10; }
  n=$((n + 1))
done; done; done; done
echo "== M1/M2 server commands and refusals = HEAD's: $n cases (2 stacks x 2 models x 11 knob args x 5 E6_PROFILE)"
m4=0
while read -r _ s m _ _ tag; do
  out="$(cmds bench/servers.sh "$s" "$m" "${tag#E7:}" unset)"
  [ "${out##*$'\n'}" = "rc=0" ] || { echo "no M4 command for $s ${tag#E7:}:"; echo "$out" | tail -3; exit 10; }
  m4=$((m4 + 1))
done < <(grep -v '^#' runs/order-e7-fit.txt)
echo "== every probe in runs/order-e7-fit.txt builds an M4 command ($m4)"

# ---- the order --------------------------------------------------------------------------------------------------------
"$PY" -I bench/make_order_e7.py --stage fit --analysis "$R/analysis" > "$t/order-e7-fit.txt"
cmp -s "$t/order-e7-fit.txt" runs/order-e7-fit.txt || { echo "make_order_e7.py does not reproduce runs/order-e7-fit.txt:"; diff "$t/order-e7-fit.txt" runs/order-e7-fit.txt | head; exit 12; }
echo "== make_order_e7.py --stage fit reproduces runs/order-e7-fit.txt ($(grep -vc '^#' runs/order-e7-fit.txt) probes)"

# ---- E0-E5's tables: the new analysis writes what HEAD's wrote -------------------------------------------------------
ana after
diff -rq "$t/before" "$t/after" > /dev/null || { echo "E0-E5 tables differ after the change:"; diff -rq "$t/before" "$t/after"; exit 11; }
echo "== E0-E5's tables unchanged by analysis/common.py's M4 entry ($(ls "$t/after" | wc -l) files, byte for byte)"

# ---- PROTOCOL.md and README.md -------------------------------------------------------------------------------------
python3 -I - "$D" "$VER" "$DATE" <<'EOF'
import pathlib, re, sys
draft, ver, date = pathlib.Path(sys.argv[1]).read_text().replace("\r\n", "\n"), sys.argv[2], sys.argv[3]
text = draft[draft.index("## Proposed text for PROTOCOL\n"):draft.index("\n## Files\n")]
row = [l for l in text.splitlines() if l.startswith("| E7 |")]
assert len(row) == 1, "the draft's E7 row"
head = "### v1.6 (draft 2026-12-09): E7 fixed before its data: configurations, fit rule, choice rule, KV left over, points"
entry = text[text.index(head):].rstrip() + "\n"
entry = entry.replace(head, f"### v{ver} ({date}): E7 fixed before its data: configurations, fit rule, choice rule, "
                            "KV left over, points")
assert "draft 2026" not in entry and "<date>" not in entry and "DRAFT" not in entry and "not installed" not in entry
assert not re.search(r"\byou\b|\byour\b", entry), "the entry speaks to 'you'"

p = pathlib.Path("PROTOCOL.md"); s = p.read_text()
m = re.search(r"\*\*Status: v1\.5, 2026-12-\d\d\*\*", s)
assert m, "PROTOCOL.md's v1.5 status line not found"
s = s[:m.start()] + f"**Status: v{ver}, {date}**" + s[m.end():]
c5 = "v1.5 fixes E6's design (capture, window, steps, categories and measures) before any of its data; see section 13."
assert s.count(c5) == 1, "the status line's v1.5 clause"
s = s.replace(c5, "v1.5 fixes E6's design (capture, window, steps, categories and measures) before any of its data; "
              "v1.6 fixes E7 (the 8B fit question) before its data; see section 13.")
why = [l for l in s.splitlines() if l.startswith("**Why not Qwen3-8B-AWQ (the original M2 pick)?**")]
assert len(why) == 1 and why[0].endswith("becomes a write-up section (E7), not a sweep model."), "section 2's note"
s = s.replace(why[0] + "\n", why[0] + " E7 (v1.6, section 13) answers it on the study's harness: model **M4** = "
              "Qwen/Qwen3-8B-AWQ @ `4da05a8edb55c6046cce958586c33b61da07bb79`, used by E7 only.\n")
rows = [l for l in s.splitlines() if l.startswith("| E7 |")]
assert len(rows) == 1 and "Does an 8B model fit? Qwen3-8B-AWQ under WSL2:" in rows[0], "section 6's v1 E7 row"
s = s.replace(rows[0] + "\n", row[0] + "\n")
assert "### v1.5 (" in s and s.index("## 13. Changes after v1") > s.index("## 12.")
s = s.rstrip("\n") + "\n\n" + entry
p.write_text(s)

r = pathlib.Path("README.md"); t = r.read_text()
old = ("before any of its data, v1.5 fixes E6 (where a step's time goes, from traces) before any of its data; see\n"
       "`PROTOCOL.md` section 13).")
new = ("before any of its data, v1.5 fixes E6 (where a step's time goes, from traces) before any of its data, v1.6 fixes\n"
       "E7 (does an 8B model fit, and with what changes) before any of its data; see `PROTOCOL.md` section 13).")
assert t.count(old) == 1 and "**Status: measurement protocol v1.5**" in t, "README status line not found"
r.write_text(t.replace(old, new).replace("**Status: measurement protocol v1.5**", f"**Status: measurement protocol v{ver}**"))
print(f"== PROTOCOL.md: status v{ver}, section 2's M4 note, section 6's E7 row, the v{ver} entry "
      f"({entry.count(chr(10))} lines); README status")
EOF

cp -p "$W/step0-log.md" docs/step0-log.md
git add -- PROTOCOL.md README.md $FILES docs/step0-log.md
echo "== staged"; git diff --cached --stat | tail -3
left="$(git status --porcelain --untracked-files=normal | grep -v '^[AM]  ' \
  | grep -vE '^\?\? data/raw/[0-9TZ]+-vllm-M2-W1-E4-chunk-4096-r[13]/$' || true)"
[ -z "$left" ] || { echo "something left unstaged:"; echo "$left"; exit 13; }
git commit -q -F - <<EOF
PROTOCOL v$VER: pre-register E7 (does an 8B model fit?)

E7 is fixed here, before any of its data exists (PROTOCOL section 6's E7 row, section 2's note
on Qwen3-8B-AWQ, and the v$VER entry in section 13).

- Model M4: Qwen/Qwen3-8B-AWQ at step 0's revision, used by E7 only. KV size 4,224 tokens in
  every configuration but default, on both stacks.
- A fixed grid of 7 server configurations per stack (default, fixed KV, 1,024-token chunks,
  trimmed CUDA graphs, no CUDA graphs, and their combinations), each probed once with W1 at
  c = 4: 14 probes in runs/order-e7-fit.txt, run whatever the results.
- A fit rule per attempt (ready, the KV size and settings in the log, no spill) and a
  pre-registered preference order that picks each stack's smallest change that fits.
- The KV left over: an estimate from the fitting run's memory peak, then one confirming probe
  per stack (SGLang's capped at 7,168 tokens).
- W3 at c = 1 and W1 at c = 4 at the chosen configuration, 3 repeats, beside M2's E1 and E2.

These follow the user's five decisions of 2026-12-10 (full grid, estimate plus probe, 3 repeats,
FP8 KV left out, E6 before E7).

Plumbing test (diag/test-e7.ps1, data/test, not data): 6 -Test runs; every flag reached the
server, the defaults failed with the memory errors the fit rule reads, and no pattern or flag
needed fixing.

The harness files are E7's drafts, built on v1.5's. Every M1/M2 server command and refusal is
v1.5's ($n cases), and analysis/common.py's M4 entry leaves E0-E5's tables byte-identical.
EOF
[ "${NO_TAG:-0}" = 1 ] || git tag "protocol-v$VER"
echo "== committed $(git rev-parse --short HEAD)$([ "${NO_TAG:-0}" = 1 ] || echo ", tagged protocol-v$VER")"
git log --oneline -n 3; git status --short | head -8 || true
