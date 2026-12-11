# #7 serving worklog: one benchmark run, Windows side (PROTOCOL section 7). It owns what only Windows can see:
# - the campaign-process check and AC power, at start and end;
# - Windows apps on the dGPU;
# - the GPU Adapter Memory counters (gpu-shared-mem.ps1, 1 Hz).
# The WSL side (bench/run.sh) does the GPU preflight, cooldown gate, server, client and run.json; then
# bench/validate.py decides VALID/INVALID. Runs before PROTOCOL v1 is frozen, and any -Test run, go to data/test.
# Usage: pwsh -File run.ps1 -Stack vllm -Model M1 -Workload W1 -Concurrency 1,2,4,8 [-Repeat 1] [-Test] [-Note "..."]
#        pwsh -File run.ps1 -Stack sglang -Model M2 -Workload W1 -Rate 0.5,1,2 [-NumRequests 200]
#        pwsh -File run.ps1 -Stack vllm -Model M2 -Workload W1 -Concurrency 1,2,4 -Experiment E4 -Knob kv-4224
# -Experiment/-Knob (PROTOCOL v1.3, E4/E5): the knob names a server setting defined in bench/servers.sh; it goes into
# the run id (<ts>-<stack>-<model>-<workload>-<experiment>-<knob>-r<repeat>) and run.json. Not with -ServerExtra.
# -Experiment E6 (PROTOCOL v1.5): the knob is the tracing level, node, graph or torch; bench/run.sh runs the server at
# its default settings and traces one point (one -Concurrency value). The Windows GPU-memory logger runs as usual, so
# condition 7 covers tracing's own GPU memory.
param(
  [Parameter(Mandatory)][ValidateSet('vllm', 'sglang')][string]$Stack,
  [Parameter(Mandatory)][ValidateSet('M1', 'M2', 'M4')][string]$Model,
  [Parameter(Mandatory)][ValidateSet('W1', 'W2', 'W3', 'W4')][string]$Workload,
  [string]$Concurrency = '', [string]$Rate = '', [int]$NumRequests = 0, [int]$Warmup = 20,
  [int]$Repeat = 1, [switch]$Test, [string]$Note = '', [string]$ServerExtra = '',
  [switch]$Crosscheck,  # W1 single point only: our client, then the native client, then ours again (PROTOCOL section 4)
  [ValidateSet('', 'E4', 'E5', 'E6', 'E7')][string]$Experiment = '', [string]$Knob = ''
)
$ErrorActionPreference = 'Stop'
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
function Test-Campaign { -not (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py|sigrok-cli' -and $_.ProcessId -ne $PID -and $_.CommandLine -notmatch 'Get-CimInstance' }) }
function Test-AC { [bool](Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline }
# Windows processes on the NVIDIA GPU (nvidia-smi.exe lists graphics and compute apps; WSL's work shows up under no app name)
function Get-WinGpuApps {
  $t = & nvidia-smi.exe 2>$null
  $start = ($t | Select-String -Pattern 'Processes:' | Select-Object -First 1).LineNumber
  if (-not $start) { return @() }
  @($t[$start..($t.Count - 1)] | Where-Object { $_ -match '^\|\s+\d+\s+\S+\s+\S+\s+\d+\s+[CG+]+\s+(\S.*?)\s+\S+\s*\|$' } | ForEach-Object { $Matches[1] })
}

if (-not (Test-Campaign)) { 'ABORT: campaign process running'; exit 3 }
if (-not (Test-AC)) { 'ABORT: not on AC power'; exit 4 }
if (($Concurrency -eq '') -eq ($Rate -eq '')) { 'give exactly one of -Concurrency or -Rate'; exit 2 }
if (($Experiment -eq '') -ne ($Knob -eq '')) { 'give both -Experiment and -Knob, or neither'; exit 2 }
if ($Knob -and $ServerExtra) { '-Knob and -ServerExtra do not go together (a knob run changes one setting only)'; exit 2 }
if ($Knob -and $Knob -notmatch '^[a-z0-9]+(-[a-z0-9]+)*$') { "bad knob id '$Knob'"; exit 2 }
if ($Knob -match '-r\d') { "knob id '$Knob' would confuse the run id's -r<repeat>"; exit 2 }
if ($Experiment -eq 'E6' -and $Knob -notin 'node', 'graph', 'torch') { "an E6 knob is the tracing level: node, graph or torch"; exit 2 }
if ($Experiment -eq 'E6' -and ($Rate -or $Concurrency -notmatch '^\d+$')) { 'an E6 run is one closed-loop point (one -Concurrency value)'; exit 2 }
# E7 (PROTOCOL v1.6): model M4 (Qwen3-8B-AWQ) runs only in E7, and E7 only on M4; the knob is [fit-]<config>[-n<N>]
if (($Model -eq 'M4') -ne ($Experiment -eq 'E7')) { 'model M4 is E7''s alone, and E7 runs use M4 (PROTOCOL v1.6)'; exit 2 }
$e7Configs = 'default|kv|kv-chunk|kv-trim|kv-chunk-trim|kv-nograph|kv-chunk-nograph'
if ($Experiment -eq 'E7' -and $Knob -notmatch "^(fit-)?($e7Configs)(-n\d+)?$") {
  "an E7 knob is [fit-]<config>[-n<N>], the config one of $($e7Configs -replace '\|', ' ')"; exit 2
}
if ($Experiment -eq 'E7' -and ($Rate -or $Concurrency -notmatch '^\d+$')) { 'an E7 run is one closed-loop point (one -Concurrency value)'; exit 2 }
if ($workspace) {
  & wsl.exe -d $distro -- bash "$(ConvertTo-WslPath $here)/bench/sync.sh"
  if ($LASTEXITCODE) { 'ABORT: harness sync failed'; exit 5 }
} else { "== clone: the repo's own bench/ runs as it is (no workspace to sync from)" }

$tag = if ($Knob) { "-$Experiment-$Knob" } else { '' }
$id = "$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))-$Stack-$Model-$Workload$tag-r$Repeat"
$kind = 'test'   # becomes 'raw' only when PROTOCOL v1 is frozen (the repo has FROZEN-v1) and -Test is not given
& wsl.exe -d $distro -- test -f "$repo/FROZEN-v1"
if (-not $Test -and $LASTEXITCODE -eq 0) { $kind = 'raw' }
$dir = "$repo/data/$kind/$id"
$winDir = Join-Path $work "runs-win"; New-Item -ItemType Directory -Force $winDir | Out-Null
$csv = Join-Path $winDir "$id-win-gpu-mem.csv"
$win = [ordered]@{ run_id = $id; kind = $kind; note = $Note; ac_start = (Test-AC); campaign_free_start = (Test-Campaign);
  win_gpu_apps_start = @(Get-WinGpuApps); windows_start = (Get-Date).ToString('o');
  # v1.3: the Windows build and WSL's resource file, recorded per run (both changed between datasets unrecorded)
  windows_build = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' | ForEach-Object { "$($_.CurrentBuild).$($_.UBR)" });
  wslconfig = $(if (Test-Path "$env:USERPROFILE\.wslconfig") { Get-Content -Raw "$env:USERPROFILE\.wslconfig" } else { '' }) }
"== run $id -> $dir"
$job = Start-Job -ScriptBlock { param($o, $s) & pwsh -NoProfile -File $s -Seconds 14400 -Out $o } -ArgumentList $csv, (Join-Path $here 'gpu-shared-mem.ps1')
Start-Sleep -Seconds 3
$sweep = if ($Concurrency) { @('--concurrency', $Concurrency) } else { @('--rate', $Rate) }
if ($NumRequests) { $sweep += @('--num-requests', "$NumRequests") }
$sweep += @('--warmup', "$Warmup")
& wsl.exe -d $distro -- env "SERVER_EXTRA=$ServerExtra" "CROSSCHECK=$([int][bool]$Crosscheck)" "EXPERIMENT=$Experiment" "KNOB=$Knob" bash "$repo/bench/run.sh" $dir $Stack $Model $Workload @sweep
$rc = $LASTEXITCODE
Start-Sleep -Seconds 2
Stop-Job $job; Remove-Job $job
$win.ac_end = (Test-AC); $win.campaign_free_end = (Test-Campaign); $win.win_gpu_apps_end = @(Get-WinGpuApps)
$win.windows_end = (Get-Date).ToString('o'); $win.run_sh_exit = $rc
$wj = Join-Path $winDir "$id-win.json"
$win | ConvertTo-Json | Set-Content -Path $wj -Encoding utf8
$wslCsv = ConvertTo-WslPath $csv; $wslWj = ConvertTo-WslPath $wj
& wsl.exe -d $distro -- bash -c "mkdir -p $dir && cp '$wslCsv' $dir/win-gpu-mem.csv && cp '$wslWj' $dir/win.json"
if ($rc -in 2, 3, 4) { "== run.sh refused to start (exit $rc); nothing measured"; exit $rc }
& wsl.exe -d $distro -- python3 "$repo/bench/validate.py" $dir
$vrc = $LASTEXITCODE
if ($Crosscheck) { & wsl.exe -d $distro -- python3 "$repo/bench/crosscheck.py" $dir }
exit $vrc
