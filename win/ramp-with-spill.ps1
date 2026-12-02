# Step 0: runs vram-ramp.py in WSL while gpu-shared-mem.ps1 logs Windows GPU Dedicated/Shared Usage at 1 Hz,
# then prints every change on the NVIDIA adapter, to find where WSL2 starts spilling to shared memory.
# Refuses to start if a paper-campaign chain is running or the laptop is on battery.
# Usage: pwsh -File ramp-with-spill.ps1 [-MaxMiB 9216] [-StepMiB 64]
param([int]$MaxMiB = 9216, [int]$StepMiB = 64)
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
$chain = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py|sigrok-cli' -and $_.ProcessId -ne $PID }
if ($chain) { "ABORT: campaign process running: $($chain.ProcessId -join ',')"; exit 3 }
if (-not (Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline) { "ABORT: not on AC power"; exit 4 }
$stamp = Get-Date -Format yyyyMMddTHHmmss
$csv = Join-Path $here "logs-step0\ramp-shared-$stamp.csv"
$out = Join-Path $here "logs-step0\ramp-probe-$stamp.txt"
$job = Start-Job -ScriptBlock { param($o) & pwsh -NoProfile -File 'C:\Users\akksh\OneDrive\Desktop\GPU\gpu-shared-mem.ps1' -Seconds 900 -Out $o } -ArgumentList $csv
Start-Sleep -Seconds 4
& wsl.exe -d Ubuntu-24.04 -- /home/akksh/serving-worklog/.venv-vllm/bin/python -I /mnt/c/Users/akksh/OneDrive/Desktop/GPU/vram-ramp.py --max-mib $MaxMiB --step-mib $StepMiB 2>&1 | Tee-Object -FilePath $out | Out-Null
Start-Sleep -Seconds 4
Stop-Job $job; Remove-Job $job
$rows = Import-Csv $csv
$nv = ($rows | Where-Object counter -eq 'dedicated usage' | Sort-Object { [int]$_.MiB } -Descending | Select-Object -First 1).adapter
"== NVIDIA adapter $nv; probe log $out; counters $csv"
$last = ''
$rows | Where-Object adapter -eq $nv | Group-Object timestamp | ForEach-Object {
  $d = ($_.Group | Where-Object counter -eq 'dedicated usage').MiB
  $s = ($_.Group | Where-Object counter -eq 'shared usage').MiB
  $k = "$d/$s"
  if ($k -ne $last) { "$($_.Name)  dedicated $d  shared $s"; $last = $k }
}
