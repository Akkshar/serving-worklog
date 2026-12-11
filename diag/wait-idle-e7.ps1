# Wait until E6's launcher has finished and the laptop is idle, then start the E7 dataset (written 2026-12-10, a copy
# of wait-idle-e6.ps1; the user: "Let's do the publishing decisions while the e6,e7 watcher waits until the gpu drops
# below 50 degrees"). PROTOCOL v1.6: E6's dataset before E7's. It only decides WHEN to call diag/start-e7.ps1
# (runs\order-e7-fit.txt, then the points order it writes); the launcher, the frozen cooldown gate, run-order.ps1 and
# the bench files are unchanged and still do every check they did.
# Idle = all of these at once, checked every -PollS seconds, held for -HoldMin minutes in a row:
#   - E6 is over: a runs-win\start-e6-*.log written after -E6Since ends with "done" and logs all 8 E6 cells VALID
#     (an E6 cell left INVALID, or the torch-profiler fallback, is the user's call first, so E7 waits);
#   - no keyboard or mouse input on this laptop for -IdleMin minutes;
#   - CPU below -CpuMax % (mean of 6 samples over each poll);
#   - dGPU at or below -GpuMaxC (the gate's 50 C), utilization <= 5 %, <= 64 MiB used (one nvidia-smi call per poll,
#     so never faster than every 30 s);
#   - on AC power; Steam closed; C: has >= 10 GB free; Windows Search not running;
#   - no launcher, run-order or campaign process already running.
# Then it starts the launcher detached (Win32_Process.Create, full pwsh path) and exits. It never stops anything.
# Stop it early: create runs-win\wait-idle-e7.stop (it exits at the next poll), or end its process. Its own stop and
# status files, so E6's watcher and this one can wait side by side.
# Status: runs-win\wait-idle-e7-status.txt holds the latest poll; the log has state changes, an hourly line and the
# launch. -DryRun polls once, prints what it would do, and exits.
# Usage: pwsh -File wait-idle-e7.ps1 -E6Since <time> [-IdleMin 10] [-HoldMin 15] [-CpuMax 15] [-GpuMaxC 50]
#          [-PollS 60] [-MaxHours 96] [-MaxRelaunch 3] [-DryRun]
param([Parameter(Mandatory)][datetime]$E6Since, [int]$IdleMin = 10, [int]$HoldMin = 15, [double]$CpuMax = 15,
      [double]$GpuMaxC = 50, [int]$PollS = 60, [double]$MaxHours = 96, [int]$MaxRelaunch = 3, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
if ($PollS -lt 30) { throw 'PollS must be >= 30 (nvidia-smi is polled once per poll)' }
$OrderFile = 'runs\order-e7-fit.txt'
$null = Resolve-Path (Join-Path $here $OrderFile)
$stamp = Get-Date -Format yyyyMMddTHHmmss
$Log = Join-Path $here "runs-win\wait-idle-e7-$stamp.log"
$Status = Join-Path $here 'runs-win\wait-idle-e7-status.txt'
$Stop = Join-Path $here 'runs-win\wait-idle-e7.stop'
$pw = (Get-Command pwsh).Source
function Write-Log($m) { Add-Content -Path $Log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" }

Add-Type @'
using System; using System.Runtime.InteropServices;
public static class IdleInput {
  [StructLayout(LayoutKind.Sequential)] struct LII { public uint cbSize; public uint dwTime; }
  [DllImport("user32.dll")] static extern bool GetLastInputInfo(ref LII p);
  public static long Ms() { var l = new LII(); l.cbSize = (uint)Marshal.SizeOf(l); if (!GetLastInputInfo(ref l)) return -1;
                            return (long)((uint)Environment.TickCount - l.dwTime); }
}
'@

function Get-Cpu {   # mean of 6 samples, one every PollS/6 s; this is also the poll's wait
  $v = for ($i = 0; $i -lt 6; $i++) {
    Start-Sleep -Seconds ([math]::Max(1, [int]($PollS / 6)))
    (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
  }
  [math]::Round(($v | Measure-Object -Average).Average, 1)
}
function Test-E6Done {   # a start-e6 log written after -E6Since that ends with "done" and counts all 8 E6 cells VALID
  $l = Get-ChildItem (Join-Path $here 'runs-win\start-e6-*.log') -ErrorAction SilentlyContinue |
    Where-Object { $_.CreationTime -ge $E6Since } | Sort-Object LastWriteTime | Select-Object -Last 1
  if (-not $l) { return $false }
  $t = Get-Content $l.FullName
  $after = $t | Where-Object { $_ -match 'E6 cells VALID after: (\d+)' } | Select-Object -Last 1
  [bool](($t[-1] -match ' done$') -and $after -and [int]([regex]::Match($after, 'after: (\d+)').Groups[1].Value) -ge 8)
}
function Get-Gpu {
  $l = & nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
  if (-not $l) { return $null }
  $p = "$l".Split(',') | ForEach-Object { [double]::Parse($_.Trim(), [Globalization.CultureInfo]::InvariantCulture) }
  [pscustomobject]@{ C = $p[0]; Util = $p[1]; MiB = $p[2] }
}

if ($DryRun) { $Log = Join-Path $env:TEMP "wait-idle-dry-$stamp.log" }
Write-Log ("start: order $OrderFile; after a start-e6 log since $($E6Since.ToString('yyyy-MM-dd HH:mm:ss')) ends 'done'; idle = no input $IdleMin min, CPU < $CpuMax %, GPU <= $GpuMaxC C, util <= 5 %, " +
           "<= 64 MiB, AC, no Steam, C: >= 10 GB, WSearch not running, no launcher; held $HoldMin min; poll $PollS s; " +
           "gives up after $MaxHours h$(if ($DryRun) { '; DRY RUN' })")
$t0 = Get-Date; $okSince = $null; $lastWhy = ''; $lastHour = -1
while ($true) {
  if (Test-Path $Stop) { Write-Log 'stop file found; exiting without starting the runs'; Remove-Item $Stop; exit 0 }
  if (((Get-Date) - $t0).TotalHours -gt $MaxHours) { Write-Log "not idle within $MaxHours h; exiting without starting the runs"; exit 0 }
  $cpu = Get-Cpu
  $g = Get-Gpu
  $idle = [IdleInput]::Ms() / 60000
  $why = @()
  if (-not (Test-E6Done)) { $why += 'e6-not-done' }
  if ($idle -lt $IdleMin) { $why += 'input' }
  if ($cpu -ge $CpuMax) { $why += 'cpu' }
  if (-not $g) { $why += 'nvidia-smi' } else {
    if ($g.C -gt $GpuMaxC) { $why += 'gpu-temp' }
    if ($g.Util -gt 5 -or $g.MiB -gt 64) { $why += 'gpu-busy' }
  }
  if (-not [bool](Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline) { $why += 'battery' }
  if (Get-Process -Name steam -ErrorAction SilentlyContinue) { $why += 'steam' }
  if ((Get-PSDrive C).Free / 1GB -lt 10) { $why += 'disk' }
  if ((Get-Service WSearch).Status -eq 'Running') { $why += 'wsearch' }
  if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'start-e7\.ps1|start-e6\.ps1|start-e4e5\.ps1|start-e3\.ps1|run-order\.ps1|chain\.py|campaign\.py' -and $_.ProcessId -ne $PID -and $_.CommandLine -notmatch 'Get-CimInstance' }) { $why += 'launcher-running' }
  $now = Get-Date
  if ($why.Count -eq 0) { if (-not $okSince) { $okSince = $now } } else { $okSince = $null }
  $held = if ($okSince) { [math]::Round(($now - $okSince).TotalMinutes, 1) } else { 0 }
  $gs = if ($g) { "GPU $($g.C) C $($g.Util) % $($g.MiB) MiB" } else { 'GPU n/a' }
  $line = "$(Get-Date $now -Format 'yyyy-MM-dd HH:mm:ss') input idle $([math]::Round($idle, 1)) min, CPU $cpu %, $gs; " +
          "$(if ($why) { 'not idle: ' + ($why -join ', ') } else { "idle for $held of $HoldMin min" })"
  Set-Content -Path $Status -Value $line
  $whyS = $why -join ','
  $hour = [int][math]::Floor(($now - $t0).TotalHours)
  if ($whyS -ne $lastWhy -or $hour -ne $lastHour) { Write-Log ($line -replace '^\S+ \S+ ', ''); $lastWhy = $whyS; $lastHour = $hour }
  if ($DryRun -and -not ($okSince -and $held -ge $HoldMin)) {
    Write-Log "DRY RUN: one poll done; would start diag\start-e7.ps1 -MaxRelaunch $MaxRelaunch once idle for $HoldMin min"; exit 0
  }
  if ($okSince -and $held -ge $HoldMin) {
    $cmd = "`"$pw`" -NoProfile -WindowStyle Hidden -File `"$here\diag\start-e7.ps1`" -MaxRelaunch $MaxRelaunch"
    if ($DryRun) { Write-Log "DRY RUN: would start: $cmd"; exit 0 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $here }
    Write-Log "idle for $held min: started the launcher (rc $($r.ReturnValue), pid $($r.ProcessId)): $cmd"
    Set-Content -Path $Status -Value "$line; LAUNCHED pid $($r.ProcessId) at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    exit 0
  }
}
