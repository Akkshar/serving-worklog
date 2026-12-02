#!/usr/bin/env bash
# Step 0 fix #2: give each venv a standard-layout CUDA_HOME made of symlinks, so JIT builds can link.
# FlashInfer and SGLang's JIT link with -L$CUDA_HOME/lib64 -lcudart and -L$CUDA_HOME/lib64/stubs -lcuda.
# The pip CUDA 13.0.88 toolkit (fix-nvcc-13.0.sh) has lib/ (not lib64/), only libcudart.so.13 (no libcudart.so),
# and no stubs/; on WSL the driver's libcuda.so lives in /usr/lib/wsl/lib. Nothing inside the venvs is modified;
# delete ~/serving-worklog/toolchain to undo.
# Usage (from Windows): wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/make-cuda-shim.sh
set -euo pipefail
R="$HOME/serving-worklog"
mkdir -p "$R/env"; cp "$0" "$R/env/make-cuda-shim.sh"
for v in vllm sglang; do
  CU="$R/.venv-$v/lib/python3.12/site-packages/nvidia/cu13"
  S="$R/toolchain/cuda-$v"
  [ -x "$CU/bin/nvcc" ] || { echo "no nvcc in $CU"; exit 1; }
  rm -rf "$S"; mkdir -p "$S/lib64/stubs"
  for d in bin include nvvm lib; do ln -s "$CU/$d" "$S/$d"; done
  ln -s "$CU/lib/libcudart.so.13" "$S/lib64/libcudart.so.13"
  ln -s "$CU/lib/libcudart.so.13" "$S/lib64/libcudart.so"
  ln -s "$CU/lib/libcudart_static.a" "$S/lib64/libcudart_static.a"
  ln -s /usr/lib/wsl/lib/libcuda.so "$S/lib64/stubs/libcuda.so"
  echo "== $S"; ls -la "$S" "$S/lib64" "$S/lib64/stubs" | grep -- '->'
  "$S/bin/nvcc" --version | tail -1
done

echo "== link test: -L\$CUDA_HOME/lib64 -lcudart -L\$CUDA_HOME/lib64/stubs -lcuda (sglang shim)"
S="$R/toolchain/cuda-sglang"; T=$(mktemp -d)
cat > "$T/t.cu" <<'EOF'
#include <cstdio>
#include <cuda.h>
__global__ void k(int *x) { x[threadIdx.x] = 2 * threadIdx.x; }
int main() {
  int dv = 0; cuDriverGetVersion(&dv);               // driver API -> needs -lcuda
  int *d, h[8]; cudaMalloc(&d, sizeof h); k<<<1, 8>>>(d);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);  // runtime API -> needs -lcudart
  printf("driver %d, h[7]=%d (expect 14)\n", dv, h[7]); return h[7] == 14 ? 0 : 1;
}
EOF
"$S/bin/nvcc" -gencode arch=compute_86,code=sm_86 -c "$T/t.cu" -o "$T/t.o"
g++ "$T/t.o" -L"$S/lib64" -lcudart -L"$S/lib64/stubs" -lcuda -o "$T/t"
LD_LIBRARY_PATH="$S/lib64" "$T/t" && echo "== LINK TEST PASS" || echo "== LINK TEST FAIL"
rm -rf "$T"
