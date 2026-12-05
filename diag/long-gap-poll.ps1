# How cool does the P0-latched GPU get when it is queried only every $Gap seconds? Then one v1-style gate check
# (10 one-second samples from WSL, same as run.sh) to see what mean the frozen gate would read right after.
param([int]$Gap = 120, [int]$Count = 7)
for ($i = 0; $i -lt $Count; $i++) {
  "{0} {1}" -f (Get-Date -Format HH:mm:ss), (& nvidia-smi --query-gpu=temperature.gpu,pstate --format=csv,noheader)
  if ($i -lt $Count - 1) { Start-Sleep -Seconds $Gap }
}
"--- v1 gate check from WSL"
wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/gate10.sh
