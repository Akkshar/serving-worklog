#!/usr/bin/env bash
# Download a Hugging Face model at a pinned revision into ~/models/<dir>, then verify every file's size against the Hub.
# Stops if the repo head no longer starts with the expected prefix (no silent upgrade). Generalises download-m2.sh.
# Usage (from Windows):
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/download-model.sh <repo> <rev-prefix> <dir-name>
set -euo pipefail
R="$HOME/serving-worklog"; PY="$R/.venv-vllm/bin/python"
REPO="$1"; PREFIX="$2"; DIR="$HOME/models/$3"; TAG="$3"
mkdir -p "$R/env" "$R/logs" "$HOME/models"; cp "$0" "$R/env/download-model.sh"
exec > >(tee -a "$R/logs/download-$TAG.log") 2>&1
echo "== start $(date -Is) $REPO -> $DIR   df: $(df -h / | tail -1)"

"$PY" - "$REPO" "$PREFIX" > "$R/logs/$TAG-expected.txt" <<'EOF'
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
REV=$(awk '/^SHA/{print $2}' "$R/logs/$TAG-expected.txt")
echo "== revision $REV"
awk '/^FILE/{n++; t+=$3} END{printf "== expected %d files, %.2f GB\n", n, t/1e9}' "$R/logs/$TAG-expected.txt"

t0=$(date +%s)
"$R/.venv-vllm/bin/hf" download "$REPO" --revision "$REV" --local-dir "$DIR"
echo "$REPO $REV" > "$DIR/REVISION"
echo "== download done in $(( $(date +%s) - t0 )) s"

bad=0
while read -r tag f sz; do
  [ "$tag" = FILE ] || continue
  got=$(stat -c %s "$DIR/$f" 2>/dev/null || echo missing)
  [ "$got" = "$sz" ] || { echo "   SIZE MISMATCH $f: expected $sz got $got"; bad=1; }
done < "$R/logs/$TAG-expected.txt"
[ $bad = 0 ] && echo "== all file sizes match the Hub"
"$PY" - "$DIR/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
print("== config:", {k: c.get(k) for k in ("architectures", "num_hidden_layers", "num_attention_heads",
      "num_key_value_heads", "hidden_size", "max_position_embeddings", "tie_word_embeddings", "torch_dtype", "sliding_window", "use_sliding_window")})
print("== quantization_config:", c.get("quantization_config"))
EOF
du -sh "$DIR"; df -h / | tail -1
echo "== MODEL DONE $(date -Is)"
