# Start the pre-registered E3 order (runs\order-e3.txt, 24 open-loop runs, about 12 h measured) at a set time, and keep
# it going through cooldown-gate refusals (written 2026-12-05; the user asked to start E3 that night).
# Why a wrapper: run-order.ps1 stops the whole session when run.ps1 refuses to start, and exit 4 from run.sh (cooldown
# gate not met in 1800 s) would end the night after one hot spell. run-order.ps1 skips cells that already have a VALID
# raw run, so calling it again resumes where it stopped. The frozen gate, run-order.ps1 and every bench file are unchanged.
#   1. wait until -StartAt;
#   2. before each session: claude-mem chroma backfill idle (< 0.3 cores over 10 s; up to 90 min), no campaign process,
#      AC power, Steam closed (waits up to 120 min for Steam to close, then stops);
#   3. run-order.ps1 -Order runs\order-e3.txt. Its own log's last line says how it ended:
#      - "session end": every line was tried; done (a cell INVALID twice stays for a later session, PROTOCOL section 7);
#      - "refused to start (exit 4)" while on AC: the cooldown gate; call it again (up to -MaxRelaunch times);
#      - anything else (campaign process, battery, GPU not clean, sync failure): stop.
#   4. log how many E3 cells (pattern rate) have a VALID run.
# Usage: pwsh -File start-e3.ps1 [-StartAt '2026-12-05 22:00'] [-MaxRelaunch 6] [-Log file] [-DryRun]
param([string]$StartAt = '', [int]$MaxRelaunch = 6, [string]$Log = '', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
$order = Join-Path $here 'runs\order-e3.txt'
function Write-Log($m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; $l; if ($Log) { Add-Content -Path $Log -Value $l } }
function Get-ChromaCores {
  $ids = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chroma' } | ForEach-Object ProcessId)
  if (-not $ids) { return 0 }
  $a = ($ids | ForEach-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).CPU } | Measure-Object -Sum).Sum
  Start-Sleep 10
  $b = ($ids | ForEach-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).CPU } | Measure-Object -Sum).Sum
  [math]::Round(($b - $a) / 10, 2)
}
function Test-OnAC { [bool](Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline }
function Get-E3Valid {
  @(& wsl.exe -d Ubuntu-24.04 -- python3 /mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/valid_cells.py | Where-Object { "$_".Trim() -like '* rate' }).Count
}

Write-Log "E3 launcher: order $order; max relaunches $MaxRelaunch$(if ($DryRun) { '; DRY RUN' })"
if ($StartAt -and -not $DryRun) {
  $when = [datetime]::Parse($StartAt)
  Write-Log "waiting until $($when.ToString('yyyy-MM-dd HH:mm'))"
  while ((Get-Date) -lt $when) { Start-Sleep 60 }
}
Write-Log "E3 cells VALID before: $(Get-E3Valid) of 24"
$rcOut = 1
for ($s = 0; $s -le $MaxRelaunch; $s++) {
  Write-Log "session $($s + 1) of up to $($MaxRelaunch + 1)"
  $t0 = Get-Date
  while (($c = Get-ChromaCores) -ge 0.3) {
    Write-Log "chroma backfill busy ($c cores); waiting"
    if (((Get-Date) - $t0).TotalMinutes -gt 90) { Write-Log 'chroma still busy after 90 min; stopping'; exit 8 }
    Start-Sleep 60
  }
  if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py' -and $_.CommandLine -notmatch 'Get-CimInstance' }) { Write-Log 'STOP: campaign process running'; exit 3 }
  if (-not (Test-OnAC)) { Write-Log 'STOP: not on AC power'; exit 4 }
  $t0 = Get-Date
  while (Get-Process -Name steam -ErrorAction SilentlyContinue) {
    if (((Get-Date) - $t0).TotalMinutes -gt 120) { Write-Log 'STOP: Steam still running after 120 min'; exit 7 }
    Write-Log 'Steam is running; waiting for it to close'
    Start-Sleep 300
  }
  $started = Get-Date
  $args2 = @('-NoProfile', '-File', (Join-Path $here 'run-order.ps1'), '-Order', $order)
  if ($DryRun) { $args2 += '-DryRun' }
  & pwsh @args2 | Out-Null
  $rc = $LASTEXITCODE
  $sessLog = Get-ChildItem (Join-Path $here 'runs-win\order-session-*.log') | Where-Object { $_.LastWriteTime -ge $started.AddSeconds(-2) } |
    Sort-Object LastWriteTime | Select-Object -Last 1
  $last = if ($sessLog) { (Get-Content $sessLog.FullName | Select-Object -Last 1) } else { '' }
  Write-Log "run-order.ps1 exit $rc; log $($sessLog.Name); last line: $last"
  if ($last -match 'session end') { $rcOut = 0; break }
  if ($last -match 'refused to start \(exit 4\)' -and (Test-OnAC)) {
    Write-Log 'cooldown gate refusal; calling run-order.ps1 again (it skips VALID cells and rests first)'
    continue
  }
  Write-Log 'STOP: run-order.ps1 ended for another reason (see its log)'; $rcOut = $rc; break
}
if ($s -gt $MaxRelaunch) { Write-Log "STOP: $MaxRelaunch relaunches used" }
Write-Log "E3 cells VALID after: $(Get-E3Valid) of 24"
Write-Log 'done'
exit $rcOut
