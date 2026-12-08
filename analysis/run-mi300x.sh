#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.5 DRAFT: rebuild data/derived-mi300x from data/raw-mi300x, data/e0-mi300x and the
# VM's step 0 (data/mi300x-step0), as run.sh does for part 1. CPU only; never writes under data/raw-mi300x,
# data/e0-mi300x or data/mi300x-step0. The E1-E3 steps run once data/raw-mi300x exists, e0.py once data/e0-mi300x does
# (E0 runs first on the VM, so it can arrive alone).
# Mirrors GPU\analysis into ~/serving-worklog/analysis (as run.sh does), runs the table steps with PLATFORM=mi300x and
# the frozen vLLM venv's Python (numpy only), writes data/derived-mi300x/MANIFEST.json and copies the .md summaries to
# GPU\analysis\out-mi300x\ for reading on Windows.
# - Model bytes aren't computed here: bootstrap.sh ran weights.py on the VM, where the models are
#   (data/mi300x-step0/model-bytes.json).
# - Unlike run.sh, an incomplete step (exit 1: runs still due) doesn't stop the others; MANIFEST.json records each
#   step's exit code, and only a complete set is final.
# - E3's order was written on the VM from E2; its header records the sha256 of the e2.csv it used. MANIFEST.json says
#   whether this e2.csv, from the same runs, has the same hash (a reproducibility check, not a gate: the VM's client
#   venv and this venv may round a percentile differently).
# Not yet: part 2's plots, and E5 (knobs.py's evidence lines are the laptop's; part 2's come from the VM's first logs).
# Usage: wsl.exe -e bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/analysis/run-mi300x.sh
set -euo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU
PY="$R/.venv-vllm/bin/python"
export PLATFORM=mi300x
D="$R/data/derived-mi300x"
HAVE_RAW=0; [ -d "$R/data/raw-mi300x" ] && [ -d "$R/data/mi300x-step0" ] && HAVE_RAW=1
HAVE_E0=0; [ -d "$R/data/e0-mi300x" ] && HAVE_E0=1
[ $HAVE_RAW = 1 ] || [ $HAVE_E0 = 1 ] \
  || { echo "no data/raw-mi300x (with data/mi300x-step0) or data/e0-mi300x in $R yet (pull-from-vm.sh brings them)"; exit 1; }
mkdir -p "$R/analysis" "$D" "$W/analysis/out-mi300x"
cp -p "$W"/analysis/*.py "$W"/analysis/*.sh "$R/analysis/"
cd "$R/analysis"
KEEP=(); for k in data/raw-mi300x data/e0-mi300x data/mi300x-step0; do [ -d "$R/$k" ] && KEEP+=("$k"); done
snap() { (cd "$R" && find "${KEEP[@]}" -type f -printf '%p %s %T@\n' | sort | sha256sum); }
before=$(snap)
declare -A RC=()
step() { local rc=0; "$PY" "$1.py" || rc=$?; RC[$1]=$rc; [ $rc -le 1 ] || { echo "$1.py failed (exit $rc)"; exit $rc; }; }
if [ $HAVE_RAW = 1 ]; then
  step collect
  step e1
  step e2
  if [ -f "$R/runs/order-mi300x-e3.txt" ]; then step e3; else RC[e3]=none; echo "e3: no runs/order-mi300x-e3.txt yet"; fi
else
  RC[collect]=none; RC[e1]=none; RC[e2]=none; RC[e3]=none; echo "collect, e1-e3: no data/raw-mi300x yet"
fi
if [ $HAVE_E0 = 1 ]; then step e0; else RC[e0]=none; echo "e0: no data/e0-mi300x yet"; fi
[ "$before" = "$(snap)" ] || { echo "${KEEP[*]} changed during analysis; this must never happen"; exit 9; }
export RC_JSON="{\"collect\": \"${RC[collect]}\", \"e1\": \"${RC[e1]}\", \"e2\": \"${RC[e2]}\", \"e3\": \"${RC[e3]}\", \"e0\": \"${RC[e0]}\"}"
"$PY" - <<'EOF'
import datetime, hashlib, json, os, pathlib, re, subprocess, numpy
R = pathlib.Path.home() / "serving-worklog"
D = R / "data/derived-mi300x"
sh = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
order = R / "runs/order-mi300x-e3.txt"
m = re.search(r"sha256 ([0-9a-f]{64})", order.read_text()) if order.exists() else None
e2 = D / "e2.csv"
out = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "platform": "mi300x",
    "repo_head": subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "repo_dirty_outside_derived": subprocess.run(["git", "-C", str(R), "status", "--porcelain", "--", ".",
        ":!data/derived-mi300x", ":!data/test-mi300x", ":!analysis"], capture_output=True, text=True).stdout.splitlines(),
    "exit_codes": json.loads(os.environ["RC_JSON"]),
    "numpy": numpy.__version__,
    "scripts": {p.name: sh(p) for p in sorted((R / "analysis").glob("*")) if p.suffix in (".py", ".sh")},
    "bench_points_py": sh(R / "bench/points.py"),
    "step0": {p.name: sh(p) for p in sorted((R / "data/mi300x-step0").glob("*.json"))},
    "e0_runs": sorted(p.name for p in (R / "data/e0-mi300x").iterdir() if p.is_dir()) if (R / "data/e0-mi300x").exists() else None,
    "e3_order_sha256": sh(order) if order.exists() else None,
    "e3_order_e2_csv_sha256": m.group(1) if m else None,
    "e2_csv_matches_e3_order": (sh(e2) == m.group(1)) if m and e2.exists() else None,
    "outputs": {p.name: sh(p) for p in sorted(D.glob("*")) if p.name != "MANIFEST.json"},
}
(D / "MANIFEST.json").write_text(json.dumps(out, indent=1) + "\n")
print("manifest:", out["repo_head"][:7], "exit codes", out["exit_codes"], "e2.csv matches E3 order:",
      out["e2_csv_matches_e3_order"])
EOF
cp -p "$D"/*.md "$W/analysis/out-mi300x/"
echo "summaries copied to GPU\\analysis\\out-mi300x"
