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
# - E6 (PROTOCOL v1.5): "E6:<level>" (node, graph or torch) goes the same way; run.ps1 and bench/run.sh trace the run.
# - E7 (PROTOCOL v1.6): "E7:<knob>" on model M4, e.g. "E7:fit-kv-trim" (a fit probe) or "E7:kv-trim" (a timed run).
# Usage: pwsh -File run-order.ps1 -Order C:\...\GPU\runs\order-e1e2.txt [-DryRun] [-MaxRuns 6]
param([Parameter(Mandatory)][string]$Order, [switch]$DryRun, [int]$MaxRuns = 0,
      [int]$RestTargetC = 47, [int]$RestPollS = 30, [int]$RestMaxS = 2700)
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
$distro = 'Ubuntu-24.04'
$log = Join-Path $here "runs-win\order-session-$(Get-Date -Format yyyyMMddTHHmmss).log"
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

# Which (repeat, stack, model, workload) cells already have a VALID raw run?
$validList = & wsl.exe -d $distro -- python3 /mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/valid_cells.py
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
  $key = "$rep $stack $model $wl $pattern $tag"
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
