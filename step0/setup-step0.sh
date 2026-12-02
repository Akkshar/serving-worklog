#!/usr/bin/env bash
# Step 0 install for the #7 serving worklog. Runs INSIDE WSL (Ubuntu-24.04).
# Downloads ~8.5 GB: vLLM 0.34.0 env, SGLang 1.0.0 env, Qwen/Qwen3-1.7B.
# Run only on an unmetered network (not akksh-hotspot) and with no E2 chain running.
# Launch from Windows:
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/setup-step0.sh
set -euo pipefail

UV="$HOME/.local/bin/uv"
R="$HOME/serving-worklog"
M1_ID="Qwen/Qwen3-1.7B"
M1_REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
M1_DIR="$HOME/models/Qwen3-1.7B"

mkdir -p "$R/env" "$R/logs" "$HOME/models"
cp "$0" "$R/env/setup-step0.sh"
cd "$R"
[ -d .git ] || git init -q
exec > >(tee -a "$R/logs/setup-step0.log") 2>&1

echo "== start $(date -Is)  uv: $("$UV" --version)"
df -h / | tail -1

t0=$(date +%s)
[ -x "$R/.venv-vllm/bin/python" ] || "$UV" venv "$R/.venv-vllm" --python /usr/bin/python3.12
"$UV" pip install --python "$R/.venv-vllm/bin/python" "vllm==0.34.0"
echo "== vllm env done in $(( $(date +%s) - t0 )) s"

t0=$(date +%s)
[ -x "$R/.venv-sglang/bin/python" ] || "$UV" venv "$R/.venv-sglang" --python /usr/bin/python3.12
"$UV" pip install --python "$R/.venv-sglang/bin/python" "sglang==1.0.0"
echo "== sglang env done in $(( $(date +%s) - t0 )) s"

t0=$(date +%s)
HFBIN="$R/.venv-vllm/bin/hf"
[ -x "$HFBIN" ] || HFBIN="$R/.venv-vllm/bin/huggingface-cli"
"$HFBIN" download "$M1_ID" --revision "$M1_REV" --local-dir "$M1_DIR"
echo "$M1_ID $M1_REV" > "$M1_DIR/REVISION"
echo "== M1 download done in $(( $(date +%s) - t0 )) s"

"$UV" pip freeze --python "$R/.venv-vllm/bin/python"   > "$R/env/freeze-vllm.txt"
"$UV" pip freeze --python "$R/.venv-sglang/bin/python" > "$R/env/freeze-sglang.txt"
"$R/.venv-vllm/bin/python"   -c "import torch, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu_ok', torch.cuda.is_available())"
"$R/.venv-sglang/bin/python" -c "import torch, sglang; print('sglang', sglang.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu_ok', torch.cuda.is_available())"
du -sh "$R/.venv-vllm" "$R/.venv-sglang" "$M1_DIR" "$HOME/.cache/uv"
df -h / | tail -1
echo "== STEP0 SETUP DONE $(date -Is)"
