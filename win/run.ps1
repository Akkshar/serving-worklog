# #7 serving worklog: one benchmark run, Windows side (PROTOCOL section 7). It owns what only Windows can see:
# - the campaign-process check and AC power, at start and end;
# - Windows apps on the dGPU;
# - the GPU Adapter Memory counters (gpu-shared-mem.ps1, 1 Hz).
# The WSL side (bench/run.sh) does the GPU preflight, cooldown gate, server, client and run.json; then
# bench/validate.py decides VALID/INVALID. Runs before PROTOCOL v1 is frozen, and any -Test run, go to data/test.
# Usage: pwsh -File run.ps1 -Stack vllm -Model M1 -Workload W1 -Concurrency 1,2,4,8 [-Repeat 1] [-Test] [-Note "..."]
#        pwsh -File run.ps1 -Stack sglang -Model M2 -Workload W1 -Rate 0.5,1,2 [-NumRequests 200]
param(
  [Parameter(Mandatory)][ValidateSet('vllm', 'sglang')][string]$Stack,
  [Parameter(Mandatory)][ValidateSet('M1', 'M2')][string]$Model,
  [Parameter(Mandatory)][ValidateSet('W1', 'W2', 'W3', 'W4')][string]$Workload,
  [string]$Concurrency = '', [string]$Rate = '', [int]$NumRequests = 0, [int]$Warmup = 20,
  [int]$Repeat = 1, [switch]$Test, [string]$Note = '', [string]$ServerExtra = '',
  [switch]$Crosscheck   # W1 single point only: our client, then the native client, then ours again (PROTOCOL section 4)
)
$ErrorActionPreference = 'Stop'
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
$distro = 'Ubuntu-24.04'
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
& wsl.exe -d $distro -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/sync.sh
if ($LASTEXITCODE) { 'ABORT: harness sync failed'; exit 5 }

$id = "$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))-$Stack-$Model-$Workload-r$Repeat"
$kind = 'test'   # becomes 'raw' only when PROTOCOL v1 is frozen (the repo has FROZEN-v1) and -Test is not given
& wsl.exe -d $distro -- test -f /home/akksh/serving-worklog/FROZEN-v1
if (-not $Test -and $LASTEXITCODE -eq 0) { $kind = 'raw' }
$dir = "/home/akksh/serving-worklog/data/$kind/$id"
$winDir = Join-Path $here "runs-win"; New-Item -ItemType Directory -Force $winDir | Out-Null
$csv = Join-Path $winDir "$id-win-gpu-mem.csv"
$win = [ordered]@{ run_id = $id; kind = $kind; note = $Note; ac_start = (Test-AC); campaign_free_start = (Test-Campaign);
  win_gpu_apps_start = @(Get-WinGpuApps); windows_start = (Get-Date).ToString('o') }
"== run $id -> $dir"
$job = Start-Job -ScriptBlock { param($o) & pwsh -NoProfile -File 'C:\Users\akksh\OneDrive\Desktop\GPU\gpu-shared-mem.ps1' -Seconds 14400 -Out $o } -ArgumentList $csv
Start-Sleep -Seconds 3
$sweep = if ($Concurrency) { @('--concurrency', $Concurrency) } else { @('--rate', $Rate) }
if ($NumRequests) { $sweep += @('--num-requests', "$NumRequests") }
$sweep += @('--warmup', "$Warmup")
& wsl.exe -d $distro -- env "SERVER_EXTRA=$ServerExtra" "CROSSCHECK=$([int][bool]$Crosscheck)" bash /home/akksh/serving-worklog/bench/run.sh $dir $Stack $Model $Workload @sweep
$rc = $LASTEXITCODE
Start-Sleep -Seconds 2
Stop-Job $job; Remove-Job $job
$win.ac_end = (Test-AC); $win.campaign_free_end = (Test-Campaign); $win.win_gpu_apps_end = @(Get-WinGpuApps)
$win.windows_end = (Get-Date).ToString('o'); $win.run_sh_exit = $rc
$wj = Join-Path $winDir "$id-win.json"
$win | ConvertTo-Json | Set-Content -Path $wj -Encoding utf8
$wslCsv = '/mnt/c/' + ($csv.Substring(3) -replace '\\', '/'); $wslWj = '/mnt/c/' + ($wj.Substring(3) -replace '\\', '/')
& wsl.exe -d $distro -- bash -c "mkdir -p $dir && cp '$wslCsv' $dir/win-gpu-mem.csv && cp '$wslWj' $dir/win.json"
if ($rc -in 2, 3, 4) { "== run.sh refused to start (exit $rc); nothing measured"; exit $rc }
& wsl.exe -d $distro -- python3 /home/akksh/serving-worklog/bench/validate.py $dir
$vrc = $LASTEXITCODE
if ($Crosscheck) { & wsl.exe -d $distro -- python3 /home/akksh/serving-worklog/bench/crosscheck.py $dir }
exit $vrc
