# #7 serving worklog: execute a pre-registered order file line by line through run.ps1 (PROTOCOL section 7).
# - Skips lines that already have a VALID run in data/raw (so a session can resume after an interruption).
# - An INVALID run is kept and re-run once, right away. A second INVALID is logged and the order moves on;
#   it gets re-run in a later session.
# - Stops the whole session if run.ps1 refuses to start (campaign process, battery, GPU not clean, cooldown timeout).
# - Rest step (added 2026-12-03 22:3x IST, from run 9 of the E1+E2 session): before every run.ps1 call, read the GPU
#   temperature once every $RestPollS seconds until a reading is <= $RestTargetC, then hand over to run.ps1 unchanged.
#   Why: with the dGPU latched in P0 at idle, the frozen gate's own 1 Hz polling heats it to a 50-53 C equilibrium
#   after a run, so the gate (mean of 10 one-second samples <= 50 C, run.sh) can time out; one query per 30 s lets it
#   sit at 46-48 C. The frozen gate and every bench file stay unchanged; the rest result goes into each run's note.
#   After $RestMaxS without reaching the target, run.ps1 is called anyway and the frozen gate decides.
# - Line format: "<repeat> <stack> <model> <workload> <list>". A list starting "rate:" (E3, 2026-12-05) is an
#   open-loop rate list and goes to run.ps1 as -Rate; any other list is a concurrency list (-Concurrency). The resume
#   check keys on the pattern too (valid_cells.py), so E2's VALID runs don't mark E3 cells as done.
# - Optional 6th field (PROTOCOL v1.3, E4/E5): "<experiment>:<knob>", e.g. "E4:kv-4224", passed to run.ps1 as
#   -Experiment/-Knob. "E4:default" is a knob run too (E4's in-session default), so it is not taken as done by an E2
#   run. The resume key ends in that tag, or "-" for a 5-field line, as valid_cells.py prints it.
# - Resume key fix (2026-12-11 00:3x IST, after the E6 dataset): the key also holds the line's list (the concurrency
#   or rate list, as run.json's sweep_args records it). Before, two lines that differed only in their list (E6 has
#   one line per concurrency) shared a key, so a resumed session skipped "vllm M2 W1 16 E6:graph" because
#   "vllm M2 W1 1 E6:graph" was VALID. The lookup now runs the same rules as bench/valid_cells.py from this file
#   (that bench file is unchanged, because run.json hashes every bench file); nothing about a run itself changes.
# - E6 (PROTOCOL v1.5): "E6:<level>" (node, graph or torch) goes the same way; run.ps1 and bench/run.sh trace the run.
# - E7 (PROTOCOL v1.6): "E7:<knob>" on model M4, e.g. "E7:fit-kv-trim" (a fit probe) or "E7:kv-trim" (a timed run).
# Usage: pwsh -File run-order.ps1 -Order C:\...\GPU\runs\order-e1e2.txt [-DryRun] [-MaxRuns 6]
param([Parameter(Mandatory)][string]$Order, [switch]$DryRun, [int]$MaxRuns = 0,
      [int]$RestTargetC = 47, [int]$RestPollS = 30, [int]$RestMaxS = 2700)
# Where this script is (2026-12-10: no paths are written in). The author's workspace has run.ps1 next to bench\,
# and each run first copies the workspace's harness into the repo (bench/sync.sh). In a clone, run.ps1 is in win\
# and the repo's own bench/ runs as it is; Windows-side files then go to $env:WORKLOG_WIN_DIR (a folder on a Windows
# drive; default ~\serving-worklog-win). The repo is ~/serving-worklog in the WSL distro ($env:WORKLOG_DISTRO, default
# Ubuntu-24.04).
$here = $PSScriptRoot
$workspace = Test-Path (Join-Path $here 'bench\sync.sh')
$work = if ($workspace) { $here } elseif ($env:WORKLOG_WIN_DIR) { $env:WORKLOG_WIN_DIR } else { Join-Path $HOME 'serving-worklog-win' }
$distro = if ($env:WORKLOG_DISTRO) { $env:WORKLOG_DISTRO } else { 'Ubuntu-24.04' }
function ConvertTo-WslPath($p) { '/mnt/' + $p.Substring(0, 1).ToLower() + '/' + ($p.Substring(3) -replace '\\', '/') }
$repo = "$((& wsl.exe -d $distro -- printenv HOME | Select-Object -First 1).Trim())/serving-worklog"
$log = Join-Path $work "runs-win\order-session-$(Get-Date -Format yyyyMMddTHHmmss).log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
function Write-Log($m) { $line = "$(Get-Date -Format s) $m"; $line; Add-Content -Path $log -Value $line }
function Wait-GpuRest {
  $t0 = Get-Date
  while ($true) {
    $raw = (& nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | Select-Object -First 1)
    $t = [int]("$raw".Trim())
    $el = [int]((Get-Date) - $t0).TotalSeconds
    if ($t -le $RestTargetC) { return "rest ${el}s to ${t}C (target <=${RestTargetC}C, poll ${RestPollS}s)" }
    if ($el -ge $RestMaxS) { return "rest timeout ${el}s at ${t}C (target <=${RestTargetC}C); frozen gate decides" }
    Start-Sleep -Seconds $RestPollS
  }
}

# Which (repeat, stack, model, workload, pattern, tag, list) cells already have a VALID raw run? valid_cells.py's
# rules plus the list (resume key fix, 2026-12-11).
$validPy = @'
import json, pathlib
for rj in sorted(pathlib.Path.home().joinpath("serving-worklog/data/raw").glob("*/run.json")):
    r = json.loads(rj.read_text())
    if r.get("validity", {}).get("valid"):
        a = r.get("sweep_args", [])
        flag = "--rate" if "--rate" in a else "--concurrency"
        pattern = "rate" if flag == "--rate" else "c"
        lst = a[a.index(flag) + 1] if flag in a and a.index(flag) + 1 < len(a) else "?"
        tag = f'{r["experiment"]}:{r["knob"]}' if r.get("knob") else "-"
        print(rj.parent.name.rsplit("-r", 1)[-1], r["stack"], r["model"], r["workload"], pattern, tag, lst)
'@
$validList = $validPy | & wsl.exe -d $distro -- python3 -
if ($LASTEXITCODE -ne 0) { Write-Log "valid-cell lookup failed (exit $LASTEXITCODE); stopping"; exit 3 }
$valid = @{}; foreach ($v in $validList) { if ($v) { $valid[$v.Trim()] = $true } }

$done = 0
foreach ($line in Get-Content $Order) {
  if ($line -match '^\s*(#|$)') { continue }
  $f = $line.Trim() -split '\s+'
  if ($f.Count -notin 5, 6) { Write-Log "SKIP malformed line: $line"; continue }
  $rep, $stack, $model, $wl, $list = $f[0..4]
  $tag = if ($f.Count -eq 6) { $f[5] } else { '-' }
  $knobArgs = @()
  if ($tag -ne '-') {
    if ($tag -notmatch '^(E4|E5|E6|E7):([a-z0-9]+(-[a-z0-9]+)*)$') { Write-Log "SKIP malformed tag: $line"; continue }
    $knobArgs = @('-Experiment', $Matches[1], '-Knob', $Matches[2])
  }
  if ($list -like 'rate:*') { $pattern = 'rate'; $sweepArg = 'Rate'; $list = $list.Substring(5) }
  else { $pattern = 'c'; $sweepArg = 'Concurrency' }
  $key = "$rep $stack $model $wl $pattern $tag $list"
  if ($valid.ContainsKey($key)) { Write-Log "already VALID: $key"; continue }
  if ($MaxRuns -and $done -ge $MaxRuns) { Write-Log "MaxRuns $MaxRuns reached; stopping"; break }
  for ($attempt = 1; $attempt -le 2; $attempt++) {
    $cmd = "run.ps1 -Stack $stack -Model $model -Workload $wl -$sweepArg $list -Repeat $rep $($knobArgs -join ' ')".TrimEnd()
    if ($DryRun) { Write-Log "DRY-RUN would rest to <=${RestTargetC}C, then run: $cmd"; break }
    $rest = Wait-GpuRest
    Write-Log "REST: $rest"
    Write-Log "START ($attempt/2): $cmd"
    $sweep = @("-$sweepArg", $list)
    & pwsh -NoProfile -File (Join-Path $here 'run.ps1') -Stack $stack -Model $model -Workload $wl @sweep -Repeat ([int]$rep) @knobArgs -Note "order $(Split-Path $Order -Leaf); $rest" 2>&1 |
      ForEach-Object { Add-Content -Path $log -Value $_; $_ } | Select-Object -Last 12
    $rc = $LASTEXITCODE
    if ($rc -eq 0) { Write-Log "VALID: $key"; break }
    if ($rc -in 2, 3, 4, 5) { Write-Log "run.ps1 refused to start (exit $rc); stopping the session"; exit $rc }
    Write-Log "INVALID (exit $rc): $key"
  }
  $done++
}
Write-Log "session end; runs started: $done"
