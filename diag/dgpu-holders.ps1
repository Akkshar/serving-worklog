# Which processes hold memory or engines on the NVIDIA adapter (luid ..._0x0000efd6)? Read-only perf counters.
param([Parameter(Mandatory)][string]$luid)  # NVIDIA LUID changes every boot; find it first
$mem = (Get-Counter '\GPU Process Memory(*)\Local Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples |
  Where-Object { $_.InstanceName -match $luid -and $_.CookedValue -gt 0 }
$eng = (Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples |
  Where-Object { $_.InstanceName -match $luid }
$pids = @($mem + $eng | ForEach-Object { if ($_.InstanceName -match '^pid_(\d+)_') { [int]$Matches[1] } } | Sort-Object -Unique)
"processes with a presence on the NVIDIA adapter: $($pids.Count)"
foreach ($p in $pids) {
  $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
  $m = $mem | Where-Object { $_.InstanceName -match "^pid_${p}_" } | ForEach-Object { '{0}={1:N1}MiB' -f ($_.Path -split '\\')[-1], ($_.CookedValue / 1MB) }
  $e = ($eng | Where-Object { $_.InstanceName -match "^pid_${p}_" } | Measure-Object CookedValue -Sum).Sum
  '{0,6} {1,-34} mem[{2}] engine_util_sum={3:N2}%' -f $p, $proc.ProcessName, ($m -join ' '), $e
}
