#!/usr/bin/env bash
# Step 0: download M2 = Qwen/Qwen3-8B-AWQ (5.68 GB), approved 2026-12-02. Pinned to the revision seen at step 0
# (prefix 4da05a8edb); stops if the repo's current head no longer matches, rather than silently taking a new one.
# Usage (from Windows): wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/download-m2.sh
set -euo pipefail
R="$HOME/serving-worklog"; PY="$R/.venv-vllm/bin/python"
M2_ID="Qwen/Qwen3-8B-AWQ"; M2_PREFIX="4da05a8edb"; M2_DIR="$HOME/models/Qwen3-8B-AWQ"
mkdir -p "$R/env" "$R/logs" "$HOME/models"; cp "$0" "$R/env/download-m2.sh"
exec > >(tee -a "$R/logs/download-m2.log") 2>&1
echo "== start $(date -Is)  df: $(df -h / | tail -1)"

# 1) resolve the full revision hash and the expected file sizes from the Hub API
"$PY" - "$M2_ID" "$M2_PREFIX" > "$R/logs/m2-expected.txt" <<'EOF'
import sys
from huggingface_hub import HfApi
repo, prefix = sys.argv[1], sys.argv[2]
info = HfApi().model_info(repo, files_metadata=True)
print("SHA", info.sha)
for s in info.siblings:
    print("FILE", s.rfilename, s.size)
if not info.sha.startswith(prefix):
    sys.exit(f"head {info.sha} does not start with {prefix}")
EOF
M2_REV=$(awk '/^SHA/{print $2}' "$R/logs/m2-expected.txt")
echo "== revision $M2_REV"
awk '/^FILE/{n++; t+=$3} END{printf "== expected %d files, %.2f GB\n", n, t/1e9}' "$R/logs/m2-expected.txt"

# 2) download at that exact revision
t0=$(date +%s)
"$R/.venv-vllm/bin/hf" download "$M2_ID" --revision "$M2_REV" --local-dir "$M2_DIR"
echo "$M2_ID $M2_REV" > "$M2_DIR/REVISION"
echo "== M2 download done in $(( $(date +%s) - t0 )) s"

# 3) verify every file's size against the API, then show the quantization config
bad=0
while read -r tag f sz; do
  [ "$tag" = FILE ] || continue
  got=$(stat -c %s "$M2_DIR/$f" 2>/dev/null || echo missing)
  [ "$got" = "$sz" ] || { echo "   SIZE MISMATCH $f: expected $sz got $got"; bad=1; }
done < "$R/logs/m2-expected.txt"
[ $bad = 0 ] && echo "== all file sizes match the Hub"
"$PY" - "$M2_DIR/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
print("== config:", {k: c.get(k) for k in ("architectures", "num_hidden_layers", "num_attention_heads",
      "num_key_value_heads", "head_dim", "hidden_size", "max_position_embeddings", "torch_dtype")})
print("== quantization_config:", c.get("quantization_config"))
EOF
du -sh "$M2_DIR"; df -h / | tail -1
echo "== M2 DONE $(date -Is)"
