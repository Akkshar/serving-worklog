#!/usr/bin/env bash
# Step 0 fix: SGLang 1.0.0 JIT-compiles its own kernels (RoPE, QK-norm) and FlashInfer's, so it needs nvcc.
# The venvs came with nvidia-cuda-nvcc/crt/nvvm 13.5.37, above the driver's CUDA 13.1 limit (standing rule).
# Pin them to 13.0.88 (matches nvrtc 13.0.88 and runtime 13.0.x) in BOTH venvs; ~99 MB download, approved 2026-12-02.
# Then compile and run a tiny sm_86 kernel to prove nvcc 13.0 output runs on driver 592.
# Usage (from Windows): wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/fix-nvcc-13.0.sh
set -euo pipefail
UV="$HOME/.local/bin/uv"; R="$HOME/serving-worklog"
mkdir -p "$R/env" "$R/logs"
cp "$0" "$R/env/fix-nvcc-13.0.sh"
exec > >(tee -a "$R/logs/fix-nvcc.log") 2>&1
echo "== start $(date -Is)"

for v in vllm sglang; do
  PY="$R/.venv-$v/bin/python"
  CH="$R/.venv-$v/lib/python3.12/site-packages/nvidia/cu13"
  echo "== $v"
  # keep the original install-time freeze; never overwrite a record
  [ -f "$R/env/freeze-$v.install.txt" ] || cp "$R/env/freeze-$v.txt" "$R/env/freeze-$v.install.txt"
  "$UV" pip install --python "$PY" "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" "nvidia-nvvm==13.0.88"
  "$UV" pip freeze --python "$PY" > "$R/env/freeze-$v.txt"
  grep -iE '^(nvidia-cuda-(nvcc|crt|nvrtc|runtime)|nvidia-nvvm|nvidia-nvjitlink|torch)==' "$R/env/freeze-$v.txt"
  "$CH/bin/nvcc" --version | tail -2
  for h in include/cuda_runtime.h include/crt/host_config.h nvvm/bin/cicc lib/libcudart.so.13; do
    [ -e "$CH/$h" ] && echo "   ok  $h" || echo "   MISSING $h"
  done
done

echo "== sm_86 compile-and-run test (sglang venv toolchain)"
CH="$R/.venv-sglang/lib/python3.12/site-packages/nvidia/cu13"
T=$(mktemp -d)
cat > "$T/t.cu" <<'EOF'
#include <cstdio>
__global__ void add(int *x) { x[threadIdx.x] += threadIdx.x; }
int main() {
  int h[32] = {0}, *d; cudaMalloc(&d, sizeof h); cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  add<<<1, 32>>>(d); cudaError_t e = cudaDeviceSynchronize();
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  int rv; cudaRuntimeGetVersion(&rv); int dv; cudaDriverGetVersion(&dv);
  printf("kernel: %s, h[31]=%d (expect 31), runtime %d, driver %d\n", cudaGetErrorString(e), h[31], rv, dv);
  return (e == cudaSuccess && h[31] == 31) ? 0 : 1;
}
EOF
"$CH/bin/nvcc" -gencode arch=compute_86,code=sm_86 -o "$T/t" "$T/t.cu" -L"$CH/lib" -Xlinker -rpath -Xlinker "$CH/lib"
LD_LIBRARY_PATH=/usr/lib/wsl/lib "$T/t" && echo "== COMPILE TEST PASS" || echo "== COMPILE TEST FAIL"
rm -rf "$T"
echo "== FIX DONE $(date -Is)"
