# Start the pre-registered E4 + E5 order (runs\order-e4e5.txt, 49 runs, 12.6-16.2 h; PROTOCOL v1.3) and keep it going
# through cooldown-gate refusals; then, as v1.3 says, the contingent r2/r3 runs of any one-repeat pair whose r1 is VALID
# (written 2026-12-08 03:3x; the user: "go ahead and run" the 14-16 h runs before sleeping). A copy of start-e3.ps1
# with the order changed and the contingent step added; the frozen gate, run-order.ps1 and every bench file unchanged.
#   1. wait until -StartAt (optional);
#   2. before each session: claude-mem chroma backfill idle (< 0.3 cores over 10 s; up to 90 min), no campaign process,
#      AC power, Steam closed (waits up to 120 min for Steam to close, then stops);
#   3. run-order.ps1 -Order runs\order-e4e5.txt. Its own log's last line says how it ended:
#      - "session end": every line was tried; done (a cell INVALID twice stays for a later session, PROTOCOL section 7);
#      - "refused to start (exit 4)" while on AC: the cooldown gate; call it again (up to -MaxRelaunch times);
#      - anything else (campaign process, battery, GPU not clean, sync failure): stop.
#   4. once the main order ends with "session end": bench/make_order_e4e5.py --contingent > runs\order-e4e5-contingent.txt
#      (reads ~/serving-worklog/data/raw; v1.3: r2 and r3 of each one-repeat pair whose r1 run is VALID). If it lists
#      runs, step 3 again on that file; if not, done.
#   5. log how many E4/E5 cells have a VALID run.
# Usage: pwsh -File start-e4e5.ps1 [-StartAt '2026-12-08 03:30'] [-MaxRelaunch 10] [-Log file] [-DryRun]
#   (log default: runs-win\start-e4e5-<time>.log)  [-OrderFile runs\order-e4e5-resume.txt]
param([string]$StartAt = '', [int]$MaxRelaunch = 10, [string]$Log = '', [switch]$DryRun, [string]$OrderFile = '')
$ErrorActionPreference = 'Stop'
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
# -OrderFile (added 2026-12-08 14:5x, after drive C: filled and stopped session 1 at 34 of 49 lines): run another order
# file, e.g. runs\order-e4e5-resume.txt (the 15 r3 lines verbatim plus one section-7 re-run), so the one-repeat pairs'
# r1 lines aren't re-run. The contingent step still follows.
$order = if ($OrderFile) { (Resolve-Path (Join-Path $here $OrderFile)).Path } else { Join-Path $here 'runs\order-e4e5.txt' }
$contingent = Join-Path $here 'runs\order-e4e5-contingent.txt'
if (-not $Log) { $Log = Join-Path $here "runs-win\start-e4e5-$(Get-Date -Format yyyyMMddTHHmmss).log" }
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
function Get-KnobValid {
  @(& wsl.exe -d Ubuntu-24.04 -- python3 /mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/valid_cells.py | Where-Object { "$_".Trim() -match ' E[45]:' }).Count
}
function Get-OrderRuns($f) { @(Get-Content $f | Where-Object { $_ -notmatch '^\s*(#|$)' }).Count }

# Runs one order file through run-order.ps1, relaunching after cooldown-gate refusals. Returns 0 on "session end".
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

Write-Log "E4/E5 launcher: order $order ($(Get-OrderRuns $order) runs); max relaunches $MaxRelaunch$(if ($DryRun) { '; DRY RUN' })"
if ($StartAt -and -not $DryRun) {
  $when = [datetime]::Parse($StartAt)
  Write-Log "waiting until $($when.ToString('yyyy-MM-dd HH:mm'))"
  while ((Get-Date) -lt $when) { Start-Sleep 60 }
}
Write-Log "E4/E5 cells VALID before: $(Get-KnobValid)"
$rcOut = Invoke-Order $order
if ($rcOut -eq 0) {
  if ($DryRun) { Write-Log 'DRY RUN: would now write the contingent order (make_order_e4e5.py --contingent) and run it if it lists runs' }
  else {
    $wslOut = '/mnt/c/Users/akksh/OneDrive/Desktop/GPU/runs/order-e4e5-contingent.txt'
    & wsl.exe -d Ubuntu-24.04 -- bash -c "python3 /mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/make_order_e4e5.py --contingent > $wslOut"
    if ($LASTEXITCODE) { Write-Log "STOP: make_order_e4e5.py --contingent exit $LASTEXITCODE"; $rcOut = 9 }
    else {
      $n = Get-OrderRuns $contingent
      Write-Log "contingent order: $n runs ($contingent, sha256 $((Get-FileHash $contingent).Hash.Substring(0, 8).ToLower())...)"
      if ($n -gt 0) { $rcOut = Invoke-Order $contingent }
    }
  }
}
Write-Log "E4/E5 cells VALID after: $(Get-KnobValid)"
Write-Log 'done'
exit $rcOut
