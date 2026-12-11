# Start the pre-registered E7 dataset (PROTOCOL v1.6) and keep it going through cooldown-gate refusals (written
# 2026-12-10; the user: "Let's do the publishing decisions while the e6,e7 watcher waits until the gpu drops below 50
# degrees"). A copy of start-e6.ps1 with E7's two stages; the frozen gate, run-order.ps1 and every bench file unchanged.
#   1. before each session: claude-mem chroma backfill idle (< 0.3 cores over 10 s; up to 90 min), no campaign process,
#      AC power, Steam closed (waits up to 120 min for Steam to close, then stops);
#   2. stage fit: run-order.ps1 -Order runs\order-e7-fit.txt (the 14 probes, committed with v1.6). Its own log's last
#      line says how it ended:
#      - "session end": every line was tried (an INVALID probe is re-run once; a probe that doesn't start or spills is
#        INVALID, and that is data for the fit rule);
#      - "refused to start (exit 4)" while on AC: the cooldown gate; call it again (up to -MaxRelaunch times);
#      - anything else (campaign process, battery, GPU not clean, sync failure): stop;
#   3. stage points: bench/make_order_e7.py --stage points (the frozen vLLM venv's Python in WSL) writes
#      runs\order-e7-points.txt from the probes' data by analysis/e7.py's rules: the confirming probes, then the 12
#      timed runs. It refuses while a probe is undone, and then this stops. If the file exists already (a relaunch),
#      the new output must equal it, or this stops;
#   4. run-order.ps1 -Order runs\order-e7-points.txt, the same way as step 2;
#   5. log how many E7 cells have a VALID run, before and after.
# Usage: pwsh -File start-e7.ps1 [-MaxRelaunch 10] [-Log file] [-DryRun]   (log default: runs-win\start-e7-<time>.log)
#   -DryRun: run-order -DryRun on the fit order, and make_order_e7.py's answer printed, not written
param([int]$MaxRelaunch = 10, [string]$Log = '', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
$order = Join-Path $here 'runs\order-e7-fit.txt'
$points = Join-Path $here 'runs\order-e7-points.txt'
if (-not $Log) { $Log = Join-Path $here "runs-win\start-e7-$(Get-Date -Format yyyyMMddTHHmmss).log" }
# Write-Host, not output: Invoke-Order's return value must be its exit code alone
function Write-Log($m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; Write-Host $l; Add-Content -Path $Log -Value $l }
function Get-ChromaCores {
  $ids = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chroma' } | ForEach-Object ProcessId)
  if (-not $ids) { return 0 }
  $a = ($ids | ForEach-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).CPU } | Measure-Object -Sum).Sum
  Start-Sleep 10
  $b = ($ids | ForEach-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).CPU } | Measure-Object -Sum).Sum
  [math]::Round(($b - $a) / 10, 2)
}
function Test-OnAC { [bool](Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline }
function Get-E7Valid {
  @(& wsl.exe -d Ubuntu-24.04 -- python3 /mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/valid_cells.py | Where-Object { "$_".Trim() -match ' E7:' }).Count
}
# make_order_e7.py --stage points: sets $script:ptsRc (its exit code) and $script:ptsOut (its output lines)
function Get-PointsOrder {
  $script:ptsOut = @(& wsl.exe -d Ubuntu-24.04 -- bash -c '~/serving-worklog/.venv-vllm/bin/python /mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/make_order_e7.py --stage points 2>&1')
  $script:ptsRc = $LASTEXITCODE
}
function Get-OrderRuns($f) { @(Get-Content $f | Where-Object { $_ -notmatch '^\s*(#|$)' }).Count }

# Runs the order through run-order.ps1, relaunching after cooldown-gate refusals. Returns 0 on "session end".
function Invoke-Order($file) {
  for ($s = 0; $s -le $MaxRelaunch; $s++) {
    Write-Log "$(Split-Path $file -Leaf): session $($s + 1) of up to $($MaxRelaunch + 1)"
    $t0 = Get-Date
    while (($c = Get-ChromaCores) -ge 0.3) {
      Write-Log "chroma backfill busy ($c cores); waiting"
      if (((Get-Date) - $t0).TotalMinutes -gt 90) { Write-Log 'chroma still busy after 90 min; stopping'; return 8 }
      Start-Sleep 60
    }
    if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py' -and $_.CommandLine -notmatch 'Get-CimInstance' }) { Write-Log 'STOP: campaign process running'; return 3 }
    if (-not (Test-OnAC)) { Write-Log 'STOP: not on AC power'; return 4 }
    $t0 = Get-Date
    while (Get-Process -Name steam -ErrorAction SilentlyContinue) {
      if (((Get-Date) - $t0).TotalMinutes -gt 120) { Write-Log 'STOP: Steam still running after 120 min'; return 7 }
      Write-Log 'Steam is running; waiting for it to close'
      Start-Sleep 300
    }
    $started = Get-Date
    $args2 = @('-NoProfile', '-File', (Join-Path $here 'run-order.ps1'), '-Order', $file)
    if ($DryRun) { $args2 += '-DryRun' }
    & pwsh @args2 | Out-Null
    $rc = $LASTEXITCODE
    $sessLog = Get-ChildItem (Join-Path $here 'runs-win\order-session-*.log') | Where-Object { $_.LastWriteTime -ge $started.AddSeconds(-2) } |
      Sort-Object LastWriteTime | Select-Object -Last 1
    $last = if ($sessLog) { (Get-Content $sessLog.FullName | Select-Object -Last 1) } else { '' }
    Write-Log "run-order.ps1 exit $rc; log $($sessLog.Name); last line: $last"
    if ($last -match 'session end') { return 0 }
    if ($last -match 'refused to start \(exit 4\)' -and (Test-OnAC)) {
      Write-Log 'cooldown gate refusal; calling run-order.ps1 again (it skips VALID cells and rests first)'
      continue
    }
    Write-Log 'STOP: run-order.ps1 ended for another reason (see its log)'; return $rc
  }
  Write-Log "STOP: $MaxRelaunch relaunches used"
  return 6
}

Write-Log "E7 launcher: fit order $order ($(Get-OrderRuns $order) runs, sha256 $((Get-FileHash $order).Hash.Substring(0, 8).ToLower())...); max relaunches $MaxRelaunch$(if ($DryRun) { '; DRY RUN' })"
Write-Log "E7 cells VALID before: $(Get-E7Valid)"
$rcOut = Invoke-Order $order
if ($rcOut -eq 0) {
  Get-PointsOrder; $rcPts = $script:ptsRc; $out = $script:ptsOut
  if ($rcPts -ne 0) {
    Write-Log "make_order_e7.py --stage points exit ${rcPts}: $($out -join ' / ')"
    if ($DryRun) { Write-Log 'DRY RUN: the points order is written once the 14 probes are done' }
    else { Write-Log 'STOP: no points order'; $rcOut = 9 }
  } elseif ($DryRun) {
    Write-Log "DRY RUN: would write $points :"; $out | ForEach-Object { Write-Log "  $_" }
  } else {
    $text = ($out -join "`n") + "`n"
    if ((Test-Path $points) -and ((Get-Content -Raw $points) -replace "`r", '') -ne $text) {
      Write-Log "STOP: $points exists and differs from make_order_e7.py's output now"; $rcOut = 10
    } else {
      if (-not (Test-Path $points)) { [IO.File]::WriteAllText($points, $text) }
      Write-Log "points order $points ($(Get-OrderRuns $points) runs, sha256 $((Get-FileHash $points).Hash.Substring(0, 8).ToLower())...):"
      Get-Content $points | Where-Object { $_ -match '^#' } | ForEach-Object { Write-Log "  $_" }
      $rcOut = Invoke-Order $points
    }
  }
}
Write-Log "E7 cells VALID after: $(Get-E7Valid)"
Write-Log 'done'
exit $rcOut
