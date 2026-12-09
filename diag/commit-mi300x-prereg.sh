#!/usr/bin/env bash
# Pre-register #7 part 2 (one MI300X) as PROTOCOL v1.4 in the LOCAL ~/serving-worklog repo: one commit plus the tag
# protocol-v1.4, before the AMD credit is activated and before any part-2 data exists (local only, no push; there is
# no remote; no attribution lines). Run only with the user's go-ahead for this commit.
# Version: by commit order (the user's decision 1, 2026-12-08). This script needs HEAD = 7d1be11, so E6's draft isn't
# committed and part 2 is v1.4. If E6 goes in first, this script stops, and part 2 becomes v1.5: revise it then.
# What it commits:
#   - PROTOCOL.md: the status line, section 10 replaced by part 2's design, and the v1.4 entry at the end of
#     section 13, all from mi300x/PROTOCOL-v1.5-draft.md ("Text for PROTOCOL.md"), relabelled v1.4, dated DATE;
#   - README.md's status line;
#   - mi300x/harness/ (without __pycache__), mi300x/PLAN.md and mi300x/hybrid-kv-rule.md;
#   - runs/order-mi300x-{pilot,e1e2,e2hc,e5}.txt, checked here: make_order_mi300x.py must write them byte for byte;
#   - the "v1.5 DRAFT" labels changed to "v1.4" in those files and in the part-2 comments of analysis/ (common.py,
#     e1.py, e2.py, e3.py, weights.py, run-mi300x.sh), checked here: HEAD's analysis and the relabelled one, run on
#     the same data/raw, write byte-identical part 1 tables;
#   - analysis/e3.py from the workspace, whose only change is its goodput check: it now allows exactly points.py's
#     rounding (the fixed 6e-4 stopped a correct 4 s CPU-test run, and could stop part 2's E3 at high rates);
#     checked here: every other analysis file equals the workspace's, and part 1's tables don't change;
#   - this script and docs/step0-log.md.
# Stops if HEAD isn't 7d1be11, the tag exists, the tree holds anything but the E4 re-run's untracked folders, part-2
# data or orders already exist, a pin other than the step-0 ones is TBD, a file has CRLF, or a check fails.
# Env: DATE (YYYY-MM-DD, required); REPO (default ~/serving-worklog; the dry run gives a clone); NO_TAG=1 (dry run).
# After the commit, on the real repo only, the workspace copies get the same labels (analysis/, mi300x/harness,
# PLAN.md, hybrid-kv-rule.md, mi300x/runs), so analysis/run.sh's mirror and later edits start from the commit.
# Usage (from PowerShell; the git identity as for commit-e4e5-prereg.sh):
#   $n = git config --global user.name; $e = git config --global user.email
#   wsl.exe -d Ubuntu-24.04 -- env "GIT_AUTHOR_NAME=$n" "GIT_AUTHOR_EMAIL=$e" "GIT_COMMITTER_NAME=$n" "GIT_COMMITTER_EMAIL=$e" DATE=<yyyy-mm-dd> bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/commit-mi300x-prereg.sh
set -euo pipefail
VER=1.4
R="${REPO:-$HOME/serving-worklog}"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
PY="$HOME/serving-worklog/.venv-vllm/bin/python"
[[ "${DATE:-}" =~ ^2026-12-[0-9]{2}$ ]] || { echo "give DATE=2026-12-DD (the commit's date, for PROTOCOL.md)"; exit 2; }
cd "$R"
[ -n "${GIT_AUTHOR_NAME:-}" ] && [ -n "${GIT_AUTHOR_EMAIL:-}" ] || { echo "no git identity passed in env"; exit 2; }
[ -z "$(git remote)" ] || [ "$R" != "$HOME/serving-worklog" ] || { echo "repo has a remote; stopping"; exit 3; }
case "$(git rev-parse HEAD)" in 7d1be11*) ;; *) echo "HEAD is not the E4/E5 outputs commit 7d1be11; stopping"; exit 4;; esac
git rev-parse -q --verify "refs/tags/protocol-v$VER" > /dev/null && { echo "tag protocol-v$VER exists; stopping"; exit 5; }
[ -z "$(git diff --cached --name-only)" ] || { echo "index not clean; stopping"; exit 6; }
# allowed: only the E4 chunk-4096 re-run's own folders (untracked until their data commit), never added here
st="$(git status --porcelain --untracked-files=normal | grep -vE '^\?\? data/raw/[0-9TZ]+-vllm-M2-W1-E4-chunk-4096-r[13]/$' || true)"
[ -z "$st" ] || { echo "unexpected repo state:"; echo "$st"; echo "stopping"; exit 7; }
for p in data/raw-mi300x data/e0-mi300x data/derived-mi300x data/mi300x-step0 mi300x; do
  [ ! -e "$p" ] || { echo "$p exists before pre-registration; stopping"; exit 8; }
done
! ls runs/order-mi300x* > /dev/null 2>&1 || { echo "runs/ already has an MI300X order; stopping"; exit 8; }
D="$W/mi300x/PROTOCOL-v1.5-draft.md"
grep -q '^### v1.5 (<date>): part 2 on one MI300X' "$D" || { echo "the draft's section 13 entry isn't where expected; stopping"; exit 8; }

# ---- the pins: everything fixed before activation is set; only the step-0 pins are TBD -----------------------------
python3 -I - "$W/mi300x/harness/pins.json" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
def tbd(d, pre=""):
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            yield from tbd(v, f"{pre}{k}.")
        elif v == "TBD":
            yield pre + k
step0 = {"rocm_version", "amdgpu_driver_version", "idle_c", "free_vram_step0_mib", "models.M2.dir",
         "models.M2.kv_tokens", "models.M3.kv_tokens", "models.M3.kv_pool_bytes", "models.M3.state_slots"}
left = set(tbd(p))
assert left == step0, f"TBD pins other than step 0's: {sorted(left ^ step0)}"
assert all("@sha256:" in v and len(v.split("@sha256:")[1]) == 64 for v in p["images"].values()), "an image isn't a digest"
for m, pm in p["models"].items():
    for src in (pm, pm.get("fallback") or pm):
        assert len(src["revision"]) == 40, f"{m}: revision isn't a commit id"
assert p["numa_balancing"] in (0, 1)
print("== pins: images by digest, revisions pinned, numa_balancing", p["numa_balancing"], "; TBD only:", ", ".join(sorted(left)))
EOF

# ---- copy the harness, the docs and the orders -------------------------------------------------------------------
mkdir -p mi300x runs diag docs
cp -r "$W/mi300x/harness" mi300x/harness
find mi300x -name __pycache__ -prune -exec rm -rf {} +
cp -p "$W/mi300x/PLAN.md" "$W/mi300x/hybrid-kv-rule.md" mi300x/
cp -p "$W"/mi300x/runs/order-mi300x-{pilot,e1e2,e2hc,e5}.txt runs/
CR="$(grep -rlI $'\r' mi300x runs/order-mi300x-* || true)"
[ -z "$CR" ] || { echo "CRLF in: $CR; stopping"; exit 9; }

# ---- part 1's tables from HEAD's analysis, before the relabel (compared below) -------------------------------------
t="$(mktemp -d)"; trap 'rm -rf "$t"' EXIT
ana() { mkdir -p "$t/$1"; (cd analysis && for f in weights collect e1 e2 e3 e0 e4 e5; do
  DERIVED_DIR="$t/$1" "$PY" -B "$f.py" > "$t/$1-$f.log" 2>&1 || { echo "$f.py ($1) failed:"; tail -5 "$t/$1-$f.log"; exit 11; }; done); }
ana before

# ---- analysis/e3.py from the workspace (its goodput check's rounding allowance); nothing else differs -------------
for f in $(cd "$W/analysis" && ls *.py *.sh); do
  [ "$f" = e3.py ] || cmp -s <(tr -d '\r' < "$W/analysis/$f") <(tr -d '\r' < "analysis/$f") \
    || { echo "analysis/$f differs from the workspace; stopping"; exit 9; }
done
cp "$W/analysis/e3.py" analysis/e3.py
[ "$(git diff --numstat -- analysis/e3.py | cut -f1,2 | tr '\t' ' ')" = "7 1" ] \
  || { echo "analysis/e3.py: not the expected goodput-check change (7 lines in, 1 out):"; git diff --stat -- analysis/e3.py; exit 9; }
echo "== analysis/e3.py: the goodput check's rounding allowance (the only analysis change besides labels)"

# ---- relabel "v1.5 DRAFT" -> "v1.4" (part 2's files and analysis/'s part-2 comments) --------------------------------
ANA="analysis/common.py analysis/e1.py analysis/e2.py analysis/e3.py analysis/weights.py analysis/run-mi300x.sh"
python3 -I - "$VER" $ANA $(find mi300x runs -type f \( -path 'mi300x/*' -o -name 'order-mi300x-*' \) | sort) <<'EOF'
import pathlib, sys
ver, files = sys.argv[1], sys.argv[2:]
n = 0
for f in files:
    p = pathlib.Path(f)
    try:
        s = p.read_bytes().decode()
    except UnicodeDecodeError:
        continue
    t = s.replace("## Design, to pre-register as PROTOCOL v1.5 (v1.4 if it's committed before E6's draft v1.4)",
                  f"## Design, pre-registered as PROTOCOL v{ver}")
    for a in ("v1.5 DRAFT", "v1.5 draft", "v1.5"):
        t = t.replace(a, f"v{ver}")
    assert "DRAFT" not in t, f"{f}: a DRAFT label is left"
    assert "v1.5" not in t, f"{f}: a v1.5 label is left"
    if t != s:
        p.write_bytes(t.encode()); n += 1
print(f"== relabelled {n} files to v{ver}")
EOF

# ---- the orders: the relabelled generator must write the committed files byte for byte ----------------------------
python3 -I mi300x/harness/make_order_mi300x.py "$t/orders" > /dev/null
for f in pilot e1e2 e2hc e5; do
  cmp -s "$t/orders/order-mi300x-$f.txt" "runs/order-mi300x-$f.txt" \
    || { echo "make_order_mi300x.py does not reproduce runs/order-mi300x-$f.txt; stopping"; exit 10; }
done
echo "== make_order_mi300x.py reproduces the 4 orders ($(cat runs/order-mi300x-*.txt | grep -vc '^#') run lines)"

# ---- part 1's tables: the relabelled analysis writes what HEAD's wrote -------------------------------------------
ana after
diff -rq "$t/before" "$t/after" > /dev/null || { echo "part 1 tables differ after the relabel:"; diff -rq "$t/before" "$t/after"; exit 11; }
echo "== part 1's tables unchanged by the relabel and e3.py's change ($(ls "$t/after" | wc -l) files, byte for byte)"

# ---- PROTOCOL.md and README.md -------------------------------------------------------------------------------------
python3 -I - "$D" "$VER" "$DATE" <<'EOF'
import pathlib, re, sys
draft, ver, date = pathlib.Path(sys.argv[1]).read_text(), sys.argv[2], sys.argv[3]
def label(s):
    for a in ("v1.5 DRAFT", "v1.5 draft", "v1.5"):
        s = s.replace(a, f"v{ver}")
    return s.replace("<date>", date)
text = draft[draft.index("## Text for PROTOCOL.md\n"):]
status = text[text.index("### Status line"):text.index("### Section 10")]
status = " ".join(l[2:].strip() for l in status.splitlines() if l.startswith("> "))
sec10 = text[text.index("## 10. Part 2: one MI300X"):text.index("### Section 13 entry")].rstrip() + "\n"
sec10 = re.sub(r"^#### 10\.", "### 10.", sec10, flags=re.M)
entry = text[text.index("### v1.5 (<date>)"):].rstrip() + "\n"
status, sec10, entry = label(status), label(sec10), label(entry)
assert "<date>" not in status + sec10 + entry and "v1.5" not in status + sec10 + entry

p = pathlib.Path("PROTOCOL.md"); s = p.read_text()
old_status = re.search(r"^\*\*Status: v1\.3, 2026-12-06\*\*.*$", s, flags=re.M)
assert old_status, "PROTOCOL.md's v1.3 status line not found"
s = s[:old_status.start()] + status + s[old_status.end():]
a, b = s.index("## 10. Part 2: MI300X (free AMD credit)\n"), s.index("## 11. Step 0")
s = s[:a] + sec10 + "\n" + s[b:]
assert "### v1.3 (2026-12-06" in s and s.index("## 13. Changes after v1") > s.index("## 12.")
s = s.rstrip("\n") + "\n\n" + entry
p.write_text(s)

r = pathlib.Path("README.md"); t = r.read_text()
old = ("**Status: measurement protocol v1.3** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2\n"
       "only how E1's roofline counts weight bytes, v1.3 fixes E4's and E5's knobs, order and analysis rules before their\n"
       "data and records the environment changes found on 2026-12-07; see `PROTOCOL.md` section 13).")
new = (f"**Status: measurement protocol v{ver}** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2\n"
       "only how E1's roofline counts weight bytes, v1.3 fixes E4's and E5's knobs, order and analysis rules before their\n"
       f"data and records the environment changes found on 2026-12-07, v{ver} fixes part 2 (the same study on one MI300X)\n"
       "before any of its data; see `PROTOCOL.md` section 13).")
assert t.count(old) == 1, "README status line not found"
r.write_text(t.replace(old, new))
print(f"== PROTOCOL.md: status v{ver}, section 10 ({sec10.count(chr(10))} lines), v{ver} entry; README status")
EOF

cp -p "$W/diag/commit-mi300x-prereg.sh" diag/
cp -p "$W/step0-log.md" docs/step0-log.md
git add -- PROTOCOL.md README.md mi300x runs/order-mi300x-pilot.txt runs/order-mi300x-e1e2.txt \
  runs/order-mi300x-e2hc.txt runs/order-mi300x-e5.txt $ANA diag/commit-mi300x-prereg.sh docs/step0-log.md
echo "== staged"; git diff --cached --stat | tail -3
left="$(git status --porcelain --untracked-files=normal | grep -v '^[AM] ' | grep -vE '^\?\? data/raw/[0-9TZ]+-vllm-M2-W1-E4-chunk-4096-r[13]/$' || true)"
[ -z "$left" ] || { echo "something left unstaged:"; echo "$left"; exit 12; }
git commit -q -F - <<EOF
PROTOCOL v$VER: pre-register #7 part 2 on one MI300X

Part 2 is the same study on one AMD Instinct MI300X (AMD Developer Cloud credit), fixed here
before the credit is activated and before any of its data exists (PROTOCOL section 10, and the
v$VER entry in section 13 with each change from part 1 and its reason).

- Stacks in Docker, pinned by digest: vLLM 0.32.0 (rocm/vllm, ROCm 10.2.0) and SGLang from main
  at 994642f (lmsysorg/sglang-rocm nightly of 2026-12-08, ROCm 10). Neither is part 1's version,
  so part 2 compares the stacks with each other on MI300X; across platforms it is descriptive.
- Models: M2 (AWQ, or the BF16 fallback on both if a stack can't serve AWQ) and M3,
  Qwen3.8-27B BF16, a hybrid-attention model. M3 gets equal KV pool bytes on both stacks, with
  SGLang keeping its own token/state split (mi300x/hybrid-kv-rule.md).
- E0, E1, E2 (c = 1..64, plus one c = 128/256 run per cell), E3 (requests per rate:
  max(200, 120 s x the top rate)) and E5 on M3; E4, E6 and E7 stay laptop questions.
- Pins in two stages: image digests, model revisions, rules and margins here; the measured
  values (ROCm, driver, idle temperature, free VRAM, KV sizes) filled at step 0 by pins.py fill.
- NUMA balancing pinned at 0 (AMD's MI300X system-optimization guide); every run checks it.
- Budget rules for paid hours: a pilot, two scripted budget checks, a fixed cut order, an uptime
  limit, short cells reported as short.
- E5's vLLM flag is --no-enable-prefix-caching: vLLM 0.32.0 has no --disable-prefix-caching.

The harness is new, in mi300x/harness/, so bench/ and its recorded hashes are untouched. Tested
end to end on the laptop's CPU against a fake amd-smi, a fake docker and a stand-in server
(mi300x/harness/test/run-cpu-test.sh); those are test values, not measurements.

analysis/e3.py's goodput check now allows exactly points.py's rounding (both values to 3
decimals). The fixed 6e-4 req/s it used stopped a correct 4 s CPU-test run, and at part 2's E3
rates it could stop real data; a count off by one is still caught on any point under ~30 min.

The "v1.5 DRAFT" labels of the draft become v$VER. HEAD's analysis and the relabelled one (with
the e3.py change) write byte-identical part 1 tables, and make_order_mi300x.py writes the four
orders byte for byte (both checked by diag/commit-mi300x-prereg.sh).
EOF
[ "${NO_TAG:-0}" = 1 ] || git tag "protocol-v$VER"
echo "== committed $(git rev-parse --short HEAD)$([ "${NO_TAG:-0}" = 1 ] || echo ", tagged protocol-v$VER")"
git log --oneline -n 2; git status --short | head -5 || true
if [ "$R" = "$HOME/serving-worklog" ]; then   # the workspace copies take the committed labels
  cp -p $ANA "$W/analysis/"
  for f in $(cd mi300x && find . -type f | sed 's#^\./##'); do cp -p "mi300x/$f" "$W/mi300x/$f"; done
  cp -p runs/order-mi300x-*.txt "$W/mi300x/runs/"
  echo "== workspace analysis/ and mi300x/ now carry the v$VER labels (the draft file keeps its own)"
fi
