# Logs Windows "GPU Adapter Memory" Dedicated and Shared Usage for every adapter at 1 Hz.
# Why: under WSL2, CUDA allocations past the ~7,867 MiB dedicated plateau (measured with ramp-with-spill.ps1) silently go
# to shared (system) memory instead of failing, and nvidia-smi does not show it. PROTOCOL section 7 condition 7:
# Dedicated Usage < 7,800 MiB, and no Shared Usage rise after warm-up.
# The NVIDIA adapter is the one whose Dedicated Usage tracks nvidia-smi's memory.used (it rises when a server loads).
# Timestamps carry the UTC offset (e.g. 2026-12-03T01:36:39+05:30) so they line up with WSL's UTC logs.
# Get-Counter -SampleInterval 1 paces the samples itself (a sleep in the loop would make it ~0.5 Hz).
# Usage: pwsh -File gpu-shared-mem.ps1 -Seconds 600 -Out C:\path\shared.csv
param([int]$Seconds = 600, [string]$Out = "$PSScriptRoot\gpu-shared-mem.csv")
$paths = (Get-Counter -ListSet 'GPU Adapter Memory').PathsWithInstances | Where-Object { $_ -match 'Shared Usage|Dedicated Usage' }
"timestamp,adapter,counter,MiB" | Set-Content -Path $Out -Encoding utf8
Get-Counter -Counter $paths -SampleInterval 1 -MaxSamples $Seconds -ErrorAction SilentlyContinue | ForEach-Object {
    $t = $_.Timestamp.ToString('yyyy-MM-ddTHH:mm:sszzz')
    $lines = foreach ($c in $_.CounterSamples) {
        $parts = $c.Path -split '\\'
        $adapter = ($parts[-2] -replace '^gpu adapter memory\(luid_0x00000000_(0x[0-9a-f]+)_phys_0\)$', '$1')
        '{0},{1},{2},{3}' -f $t, $adapter, $parts[-1], [math]::Round($c.CookedValue / 1MB)
    }
    $lines | Add-Content -Path $Out -Encoding utf8
}
