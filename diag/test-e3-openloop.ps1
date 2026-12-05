# Open-loop (E3-style) -Test runs on real servers before E3: one per stack, M1 W1, rates 0.25 and 4.4 req/s, 40 requests
# each (planned 2026-12-05). Why: SGLang hasn't run the v1.1 client yet, and the open-loop path (client --rate) has only
# run against a stand-in server. 0.25 req/s leaves Poisson gaps of several seconds (about 11 of 39 over the servers' 5 s
# keep-alive), the case where v1's pool race would recur; 4.4 req/s is E3's top M1 W1 rate (past both stacks' E2
# capacity), so many requests are in flight at once. -Test runs go to data/test, never data/raw.
# Per cell (vllm, then sglang), up to -Attempts tries, each as retry-test-v11.ps1 does it:
#   1. wait until the claude-mem chroma backfill is idle (< 0.3 cores over 10 s);
#   2. rest: one Windows nvidia-smi read every 30 s until <= 47 C (max 45 min; a timeout uses up the attempt);
#   3. re-check campaign / AC / Steam, then run.ps1 -Test. Exit 4 (cooldown gate not met) tries again; any other exit
#      (0 VALID, 1 INVALID) ends the cell and moves to the next one. A campaign process, battery or Steam stops it all.
# Then diag/check-e3-test.py reads both runs (validity, errors, arrival schedule, points.py match) into the log.
# Usage: pwsh -File test-e3-openloop.ps1 [-StartAt '2026-12-06 01:00'] [-Attempts 4] [-Log file]
param([string]$StartAt = '', [int]$Attempts = 4, [string]$Log = '')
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

$t0Script = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
if ($StartAt) {
  $when = [datetime]::Parse($StartAt)
  Write-Log "waiting until $($when.ToString('yyyy-MM-dd HH:mm'))"
  while ((Get-Date) -lt $when) { Start-Sleep 60 }
}
$results = @{}
foreach ($stack in 'vllm', 'sglang') {
  $rc = -1
  :attempt for ($n = 1; $n -le $Attempts; $n++) {
    Write-Log "$stack attempt $n of $Attempts"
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
    Write-Log "START run.ps1 -Test $stack M1 W1 -Rate 0.25,4.4 -NumRequests 40"
    & pwsh -NoProfile -File C:\Users\akksh\OneDrive\Desktop\GPU\run.ps1 -Stack $stack -Model M1 -Workload W1 -Rate '0.25,4.4' -NumRequests 40 -Repeat 1 -Test -Note "open-loop check before E3 (v1.1 client), night attempt $n"
    $rc = $LASTEXITCODE
    Write-Log "run.ps1 exit $rc"
    if ($rc -ne 4) { break }
  }
  $results[$stack] = $rc
}
Write-Log "exits: vllm $($results['vllm']), sglang $($results['sglang'])"
Write-Log 'CHECK diag/check-e3-test.py'
& wsl.exe -d Ubuntu-24.04 -- /home/akksh/serving-worklog/.venv-vllm/bin/python /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/check-e3-test.py --since $t0Script 2>&1 |
  ForEach-Object { Write-Log "  $_" }
Write-Log 'done'
