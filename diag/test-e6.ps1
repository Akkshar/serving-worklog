# E6 plumbing -Test runs before PROTOCOL v1.5 is committed (drafted 2026-12-09): 6 runs through the real path
# (run.ps1 -Experiment E6 -Knob <level> -> bench/run.sh -> nsys or the torch profiler -> bench/e6_trigger.py ->
# bench/e6_extract.py -> validate.py), M2 x W1, the real point sizes (32 requests at c = 1, 128 at c = 16):
#   - each stack at node level, c = 1 and c = 16: these name the marker, complete the kernel name patterns, and run
#     the 255-step check and vLLM's NVTX check; they also give the pre-capture ITL against E4:default's slowest repeat;
#   - each stack's torch-profiler fallback at c = 16: it shows the fallback works, and whether Kineto shows the
#     kernels inside CUDA graphs.
# Why: nsys has never run on this machine, and no capture, trigger or export has run on a real server.
# -Test runs go to data/test, never data/raw, and are not results. They can fix plumbing only (the marker, the kernel
# name patterns, the trigger's request count, the stop timeout, the extractor's table and column names), never a cell,
# c, the 1,024-step window, a category, a measure or a rule (PROTOCOL v1.5, section 13).
# Per cell, up to -Attempts tries, as test-e4e5.ps1 does it:
#   1. wait until the claude-mem chroma backfill is idle (< 0.3 cores over 10 s);
#   2. rest: one Windows nvidia-smi read every 30 s until <= 47 C (max -RestMaxS; a timeout uses up the attempt);
#   3. re-check campaign / AC / Steam, C: free space (>= 10 GB; the traces live in WSL's disk, which is on C:) and
#      Windows Search (stopped), then run.ps1 -Test. Exit 3 (GPU not clean) or 4 (cooldown gate not met) tries again;
#      any other exit (0 VALID, 1 INVALID or no start, 2 bad arguments or nsys missing) ends the cell. A campaign
#      process, battery, Steam, a full drive or Windows Search stops it all.
# Then diag/check-e6-test.py reads every run into the log.
# Usage: pwsh -File test-e6.ps1 [-Only 'vllm 1 E6:node','sglang 16 E6:torch'] [-StartAt '2026-12-10 01:00']
#        [-Attempts 3] [-RestMaxS 2700] [-Log file]
param([string[]]$Only = @(), [string]$StartAt = '', [int]$Attempts = 3, [int]$RestMaxS = 2700, [string]$Log = '')
$ErrorActionPreference = 'Stop'
$cells = @(
  'vllm 1 E6:node', 'sglang 1 E6:node', 'sglang 16 E6:node', 'vllm 16 E6:node',
  'vllm 16 E6:torch', 'sglang 16 E6:torch'
)
if ($Only) {
  $bad = @($Only | Where-Object { $_ -notin $cells })
  if ($bad) { "unknown cell(s): $($bad -join '; ')"; exit 2 }
  $cells = @($cells | Where-Object { $_ -in $Only })
}
if (-not $Log) { $Log = "C:\Users\akksh\OneDrive\Desktop\GPU\runs-win\test-e6-$(Get-Date -Format yyyyMMddTHHmmss).log" }
function Write-Log($m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; $l; Add-Content -Path $Log -Value $l }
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
Write-Log "E6 plumbing tests: $($cells.Count) cell(s), M2 W1; run ids from $t0Script"
$results = [ordered]@{}
foreach ($cell in $cells) {
  $stack, $c, $tag = $cell -split ' '
  $exp, $knob = $tag -split ':'
  $rc = -1
  :attempt for ($n = 1; $n -le $Attempts; $n++) {
    Write-Log "$cell attempt $n of $Attempts"
    $t0 = Get-Date
    while (($cc = Get-ChromaCores) -ge 0.3) {
      Write-Log "chroma backfill busy ($cc cores); waiting"
      if (((Get-Date) - $t0).TotalMinutes -gt 90) { Write-Log 'chroma still busy after 90 min; stopping'; exit 8 }
      Start-Sleep 60
    }
    $t0 = Get-Date
    while ($true) {
      $q = (& nvidia-smi.exe --query-gpu=pstate,temperature.gpu --format=csv,noheader) -split ',\s*'
      Write-Log "REST $($q[0]) $($q[1]) C"
      if ([int]$q[1] -le 47) { break }
      if (((Get-Date) - $t0).TotalSeconds -gt $RestMaxS) { Write-Log "REST timeout ($RestMaxS s)"; $rc = 6; continue attempt }
      Start-Sleep 30
    }
    if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py' -and $_.CommandLine -notmatch 'Get-CimInstance' }) { Write-Log 'ABORT: campaign process'; exit 3 }
    if (-not [bool](Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline) { Write-Log 'ABORT: not on AC'; exit 4 }
    if (Get-Process -Name steam -ErrorAction SilentlyContinue) { Write-Log 'ABORT: Steam running'; exit 7 }
    $freeGB = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
    if ($freeGB -lt 10) { Write-Log "ABORT: C: has $freeGB GB free (< 10)"; exit 9 }
    if ((Get-Service WSearch -ErrorAction SilentlyContinue).Status -eq 'Running') { Write-Log 'ABORT: Windows Search is running'; exit 9 }
    Write-Log "START run.ps1 -Test $stack M2 W1 -Concurrency $c -Experiment $exp -Knob $knob (C: $freeGB GB free)"
    & pwsh -NoProfile -File C:\Users\akksh\OneDrive\Desktop\GPU\run.ps1 -Stack $stack -Model M2 -Workload W1 -Concurrency $c `
      -Repeat 1 -Test -Experiment $exp -Knob $knob -Note "E6 plumbing test, attempt $n" 2>&1 |
      ForEach-Object { Add-Content -Path $Log -Value "    $_"; $_ } | Select-Object -Last 8
    $rc = $LASTEXITCODE
    Write-Log "run.ps1 exit $rc"
    if ($rc -notin 3, 4) { break }
  }
  $results[$cell] = $rc
}
Write-Log ('exits: ' + (($results.GetEnumerator() | ForEach-Object { "$($_.Key) = $($_.Value)" }) -join '; '))
Write-Log 'CHECK diag/check-e6-test.py'
& wsl.exe -d Ubuntu-24.04 -- /home/akksh/serving-worklog/.venv-vllm/bin/python /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/check-e6-test.py --since $t0Script 2>&1 |
  ForEach-Object { Write-Log "  $_" }
Write-Log 'done'
