# E7 plumbing -Test runs before PROTOCOL v1.6 is committed (drafted 2026-12-10): 6 runs through the real path
# (run.ps1 -Model M4 -Experiment E7 -Knob fit-<config> -> bench/run.sh -> servers.sh's e7_cmd -> validate.py), W1 at
# c = 4, 32 requests, as the fit probes run:
#   - each stack's `default`: a failed start is recorded, with the error line the fit rule looks for;
#   - each stack's `kv-trim` and `kv-nograph`: the fixed KV size, SGLang's fraction F(4,224) = 0.94, the graph switches
#     and the client's exact-length Qwen3 prompts, and the vLLM cudagraph_mode pattern (a guess until this test).
# Why: model M4 has never run through bench/run.sh, and E7's flags have never been passed to these stacks.
# -Test runs go to data/test, never data/raw, and are not results. They can fix only how a setting is passed or
# recognised (a flag's spelling, an evidence or memory-error pattern), never the grid, the order or a rule (PROTOCOL
# v1.6, section 13).
# Per cell, up to -Attempts tries, as test-e6.ps1 does it:
#   1. wait until the claude-mem chroma backfill is idle (< 0.3 cores over 10 s);
#   2. rest: one Windows nvidia-smi read every 30 s until <= 47 C (max -RestMaxS; a timeout uses up the attempt);
#   3. re-check campaign / AC / Steam, C: free space (>= 10 GB) and Windows Search (stopped), then run.ps1 -Test.
#      Exit 3 (GPU not clean) or 4 (cooldown gate not met) tries again; any other exit (0 VALID, 1 INVALID or no start,
#      2 bad arguments) ends the cell. A campaign process, battery, Steam, a full drive or Windows Search stops it all.
# Then diag/check-e7-test.py reads every run into the log.
# Usage: pwsh -File test-e7.ps1 [-Only 'vllm fit-default','sglang fit-kv-trim'] [-StartAt '2026-12-10 01:00']
#        [-Attempts 3] [-RestMaxS 2700] [-Log file]
param([string[]]$Only = @(), [string]$StartAt = '', [int]$Attempts = 3, [int]$RestMaxS = 2700, [string]$Log = '')
$ErrorActionPreference = 'Stop'
$cells = @(
  'vllm fit-default', 'sglang fit-default', 'sglang fit-kv-trim', 'vllm fit-kv-trim',
  'vllm fit-kv-nograph', 'sglang fit-kv-nograph'
)
if ($Only) {
  $bad = @($Only | Where-Object { $_ -notin $cells })
  if ($bad) { "unknown cell(s): $($bad -join '; ')"; exit 2 }
  $cells = @($cells | Where-Object { $_ -in $Only })
}
if (-not $Log) { $Log = "C:\Users\akksh\OneDrive\Desktop\GPU\runs-win\test-e7-$(Get-Date -Format yyyyMMddTHHmmss).log" }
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
Write-Log "E7 plumbing tests: $($cells.Count) cell(s), M4 W1 c = 4; run ids from $t0Script"
$results = [ordered]@{}
foreach ($cell in $cells) {
  $stack, $knob = $cell -split ' '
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
    Write-Log "START run.ps1 -Test $stack M4 W1 -Concurrency 4 -Experiment E7 -Knob $knob (C: $freeGB GB free)"
    & pwsh -NoProfile -File C:\Users\akksh\OneDrive\Desktop\GPU\run.ps1 -Stack $stack -Model M4 -Workload W1 -Concurrency 4 `
      -Repeat 1 -Test -Experiment E7 -Knob $knob -Note "E7 plumbing test, attempt $n" 2>&1 |
      ForEach-Object { Add-Content -Path $Log -Value "    $_"; $_ } | Select-Object -Last 8
    $rc = $LASTEXITCODE
    Write-Log "run.ps1 exit $rc"
    if ($rc -notin 3, 4) { break }
  }
  $results[$cell] = $rc
}
Write-Log ('exits: ' + (($results.GetEnumerator() | ForEach-Object { "$($_.Key) = $($_.Value)" }) -join '; '))
Write-Log 'CHECK diag/check-e7-test.py'
& wsl.exe -d Ubuntu-24.04 -- /home/akksh/serving-worklog/.venv-vllm/bin/python /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/check-e7-test.py --since $t0Script 2>&1 |
  ForEach-Object { Write-Log "  $_" }
Write-Log 'done'
