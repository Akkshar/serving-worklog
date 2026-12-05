# The v1.1 real-server -Test cell (vLLM M1 W2, c=1..64), with a rest step before each attempt.
# Evening attempts on 2026-12-04 hit the frozen cooldown gate (P0 latch + warm room), so this can wait for a start time.
# Per attempt (up to -Attempts):
#   1. wait until the claude-mem chroma backfill is idle (< 0.3 cores over 10 s);
#   2. rest: one Windows nvidia-smi read every 30 s until <= 47 C (max 45 min), as run-order.ps1 does;
#   3. re-check campaign / AC / Steam, then run run.ps1 -Test. Stop on any exit other than 4 (gate not met).
# A rest timeout (exit 6) uses up the attempt and the next attempt rests again (2026-12-04 night: the GPU sat at 48 C at 23:50).
# Usage: pwsh -File retry-test-v11.ps1 [-WaitPid N] [-StartAt '2026-12-04 23:30'] [-Attempts 3] [-Log file]
param([int]$WaitPid = 0, [string]$StartAt = '', [int]$Attempts = 1, [string]$Log = '')
$ErrorActionPreference = 'Stop'
function Write-Log($m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; $l; if ($Log) { Add-Content -Path $Log -Value $l } }
function Get-ChromaCores {
  $ids = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chroma' } | ForEach-Object ProcessId)
  if (-not $ids) { return 0 }
  $a = ($ids | ForEach-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).CPU } | Measure-Object -Sum).Sum
  Start-Sleep 10
  $b = ($ids | ForEach-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).CPU } | Measure-Object -Sum).Sum
  [math]::Round(($b - $a) / 10, 2)
}

if ($WaitPid) { Write-Log "waiting for pid $WaitPid"; while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep 15 }; Write-Log "pid $WaitPid exited" }
if ($StartAt) {
  $when = [datetime]::Parse($StartAt)
  Write-Log "waiting until $($when.ToString('yyyy-MM-dd HH:mm'))"
  while ((Get-Date) -lt $when) { Start-Sleep 60 }
}
$rc = -1
:attempt for ($n = 1; $n -le $Attempts; $n++) {
  Write-Log "attempt $n of $Attempts"
  $t0 = Get-Date
  while (($c = Get-ChromaCores) -ge 0.3) {
    Write-Log "chroma backfill busy ($c cores); waiting"
    if (((Get-Date) - $t0).TotalMinutes -gt 90) { Write-Log 'chroma still busy after 90 min; stopping'; exit 8 }
    Start-Sleep 60
  }
  $t0 = Get-Date
  while ($true) {
    $q = (& nvidia-smi.exe --query-gpu=pstate,temperature.gpu --format=csv,noheader) -split ',\s*'
    Write-Log "REST $($q[0]) $($q[1]) C"
    if ([int]$q[1] -le 47) { break }
    if (((Get-Date) - $t0).TotalSeconds -gt 2700) { Write-Log 'REST timeout (45 min)'; $rc = 6; continue attempt }
    Start-Sleep 30
  }
  if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py' -and $_.CommandLine -notmatch 'Get-CimInstance' }) { Write-Log 'ABORT: campaign process'; exit 3 }
  if (-not [bool](Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline) { Write-Log 'ABORT: not on AC'; exit 4 }
  if (Get-Process -Name steam -ErrorAction SilentlyContinue) { Write-Log 'ABORT: Steam running'; exit 7 }
  Write-Log 'START run.ps1 -Test vllm M1 W2 (v1.1 client check)'
  & pwsh -NoProfile -File C:\Users\akksh\OneDrive\Desktop\GPU\run.ps1 -Stack vllm -Model M1 -Workload W2 -Concurrency 1,2,4,8,16,32,64 -Repeat 1 -Test -Note "v1.1 client check on a real server (keep-alive fix), night attempt $n"
  $rc = $LASTEXITCODE
  Write-Log "run.ps1 exit $rc"
  if ($rc -ne 4) { break }
}
exit $rc
