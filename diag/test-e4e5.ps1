# E4/E5 plumbing -Test runs before PROTOCOL v1.3 is committed (drafted 2026-12-06): one run per knob and stack, M2,
# c = 64 only, 128 requests, through the real path (run.ps1 -Experiment/-Knob -> bench/run.sh -> servers.sh knob ->
# validate.py). Why: no knob flag has run on a real server yet. Each test checks that the server starts with the flag,
# logs the setting and the KV size the knob asks for, serves c = 64 (the point with the most sequences in flight, so
# the memory peak) without a spill, and writes experiment/knob/kv_tokens into run.json. E4:default is not tested: its
# command is v1.2's (checked offline). E5 tests both settings on W4, which has never run.
# -Test runs go to data/test, never data/raw, and are not results. They can fix plumbing only (a flag's spelling, a
# log pattern), never a knob's value, a cell or the order (PROTOCOL v1.3, section 13).
# Per cell, up to -Attempts tries, as test-e3-openloop.ps1 does it:
#   1. wait until the claude-mem chroma backfill is idle (< 0.3 cores over 10 s);
#   2. rest: one Windows nvidia-smi read every 30 s until <= 47 C (max -RestMaxS, default 45 min; a timeout uses up
#      the attempt). At night the idle GPU can sit at 52-60 C in P0 for hours, so a long -RestMaxS keeps the first
#      cell from being skipped (relaunched 2026-12-07 00:10 with 4 h, after 23:54-00:08 at 52-60 C);
#   3. re-check campaign / AC / Steam, then run.ps1 -Test. Exit 3 (GPU not clean) or 4 (cooldown gate not met) tries
#      again; any other exit (0 VALID, 1 INVALID or no start, 2 bad arguments) ends the cell. A campaign process,
#      battery or Steam stops it all.
# Then diag/check-e4e5-test.py reads every run into the log (knob evidence, KV tokens, validity).
# Usage: pwsh -File test-e4e5.ps1 [-Only 'sglang W1 E4:graphs-64','vllm W4 E5:default'] [-StartAt '2026-12-07 01:00']
#        [-Attempts 3] [-NumRequests 128] [-RestMaxS 2700] [-Log file]
param([string[]]$Only = @(), [string]$StartAt = '', [int]$Attempts = 3, [int]$NumRequests = 128, [int]$RestMaxS = 2700,
      [string]$Log = '')
$ErrorActionPreference = 'Stop'
$cells = @(
  'vllm W1 E4:kv-4224', 'sglang W1 E4:kv-4224',
  'vllm W1 E4:maxseqs-15', 'sglang W1 E4:maxseqs-15',
  'vllm W1 E4:chunk-1024', 'sglang W1 E4:chunk-1024',
  'vllm W1 E4:chunk-4096', 'sglang W1 E4:chunk-4096',
  'vllm W1 E4:graphs-8', 'sglang W1 E4:graphs-64', 'vllm W1 E4:attn-flashinfer',
  'vllm W1 E4:fp8-kv', 'sglang W1 E4:fp8-kv',
  'vllm W4 E5:default', 'sglang W4 E5:default', 'vllm W4 E5:prefix-off', 'sglang W4 E5:prefix-off'
)
if ($Only) {
  $bad = @($Only | Where-Object { $_ -notin $cells })
  if ($bad) { "unknown cell(s): $($bad -join '; ')"; exit 2 }
  $cells = @($cells | Where-Object { $_ -in $Only })
}
if (-not $Log) { $Log = "C:\Users\akksh\OneDrive\Desktop\GPU\runs-win\test-e4e5-$(Get-Date -Format yyyyMMddTHHmmss).log" }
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
Write-Log "E4/E5 plumbing tests: $($cells.Count) cell(s), M2, c=64, $NumRequests requests; run ids from $t0Script"
$results = [ordered]@{}
foreach ($cell in $cells) {
  $stack, $wl, $tag = $cell -split ' '
  $exp, $knob = $tag -split ':'
  $rc = -1
  :attempt for ($n = 1; $n -le $Attempts; $n++) {
    Write-Log "$cell attempt $n of $Attempts"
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
      if (((Get-Date) - $t0).TotalSeconds -gt $RestMaxS) { Write-Log "REST timeout ($RestMaxS s)"; $rc = 6; continue attempt }
      Start-Sleep 30
    }
    if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py' -and $_.CommandLine -notmatch 'Get-CimInstance' }) { Write-Log 'ABORT: campaign process'; exit 3 }
    if (-not [bool](Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline) { Write-Log 'ABORT: not on AC'; exit 4 }
    if (Get-Process -Name steam -ErrorAction SilentlyContinue) { Write-Log 'ABORT: Steam running'; exit 7 }
    Write-Log "START run.ps1 -Test $stack M2 $wl -Concurrency 64 -NumRequests $NumRequests -Experiment $exp -Knob $knob"
    & pwsh -NoProfile -File C:\Users\akksh\OneDrive\Desktop\GPU\run.ps1 -Stack $stack -Model M2 -Workload $wl -Concurrency 64 `
      -NumRequests $NumRequests -Repeat 1 -Test -Experiment $exp -Knob $knob -Note "E4/E5 plumbing test, attempt $n" 2>&1 |
      ForEach-Object { Add-Content -Path $Log -Value "    $_"; $_ } | Select-Object -Last 6
    $rc = $LASTEXITCODE
    Write-Log "run.ps1 exit $rc"
    if ($rc -notin 3, 4) { break }
  }
  $results[$cell] = $rc
}
Write-Log ('exits: ' + (($results.GetEnumerator() | ForEach-Object { "$($_.Key) = $($_.Value)" }) -join '; '))
Write-Log 'CHECK diag/check-e4e5-test.py'
& wsl.exe -d Ubuntu-24.04 -- /home/akksh/serving-worklog/.venv-vllm/bin/python /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/check-e4e5-test.py --since $t0Script 2>&1 |
  ForEach-Object { Write-Log "  $_" }
Write-Log 'done'
