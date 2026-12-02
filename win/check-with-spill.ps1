# Runs serve-check.sh (one stack, one model) inside WSL while logging Windows GPU shared/dedicated memory,
# then reports the NVIDIA adapter's shared-usage rise (spill check, PROTOCOL section 7 condition 7).
# Refuses to start if a paper-campaign chain is running.
# Usage: pwsh -File check-with-spill.ps1 -Stack vllm -Model Qwen3-1.7B -Label std-default [-- extra server args]
# Plain (non-advanced) param block on purpose: unknown tokens such as --mem-fraction-static land in $args
# instead of failing parameter binding.
param([string]$Stack, [string]$Model, [string]$Label)
$ServerArgs = @($args)
if ($Stack -notin 'vllm', 'sglang' -or -not $Model -or -not $Label) { "usage: -Stack vllm|sglang -Model <dir> -Label <label> [server args]"; exit 2 }
$here = 'C:\Users\akksh\OneDrive\Desktop\GPU'
$chain = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'chain\.py|campaign\.py|sigrok-cli' }
if ($chain) { "ABORT: campaign process running: $($chain.ProcessId -join ',')"; exit 3 }
$ac = (Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).PowerOnline
if (-not $ac) { "ABORT: not on AC power"; exit 4 }
$csv = Join-Path $here "logs-step0\shared-$Stack-$Model-$Label-$(Get-Date -Format yyyyMMddTHHmmss).csv"
New-Item -ItemType Directory -Force (Split-Path $csv) | Out-Null
$job = Start-Job -ScriptBlock { param($o) & pwsh -NoProfile -File 'C:\Users\akksh\OneDrive\Desktop\GPU\gpu-shared-mem.ps1' -Seconds 2400 -Out $o } -ArgumentList $csv
Start-Sleep -Seconds 3
$wslArgs = @('-d', 'Ubuntu-24.04', '--', 'bash', '/mnt/c/Users/akksh/OneDrive/Desktop/GPU/serve-check.sh', $Stack, $Model, $Label) + $ServerArgs
& wsl.exe @wslArgs 2>&1 | Out-String -Width 500
Stop-Job $job; Remove-Job $job
# The NVIDIA adapter = the one with the largest dedicated usage in this log.
$rows = Import-Csv $csv
$nv = ($rows | Where-Object counter -eq 'dedicated usage' | Sort-Object { [int]$_.MiB } -Descending | Select-Object -First 1).adapter
$sh = $rows | Where-Object { $_.adapter -eq $nv -and $_.counter -eq 'shared usage' } | ForEach-Object { [int]$_.MiB }
$de = $rows | Where-Object { $_.adapter -eq $nv -and $_.counter -eq 'dedicated usage' } | ForEach-Object { [int]$_.MiB }
"== spill check ($nv): dedicated max $(($de | Measure-Object -Maximum).Maximum) MiB; shared first $($sh[0]) / max $(($sh | Measure-Object -Maximum).Maximum) MiB; log $csv"
