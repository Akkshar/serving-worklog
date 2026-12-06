# Read the Windows Memory Diagnostic result (read-only; no admin needed).
# Run after the memory test has rebooted back into Windows. The test itself is started after E3 with
#   Start-Process mdsched.exe   (UAC; pick "Restart now" or "Check for problems the next time I start")
# At the blue test screen, F1 opens options: Test Mix = Extended (slower, catches marginal faults), F10 to apply.
param([int]$Days = 14)
$ev = Get-WinEvent -FilterHashtable @{ LogName = 'System'; ProviderName = 'Microsoft-Windows-MemoryDiagnostics-Results'; StartTime = (Get-Date).AddDays(-$Days) } -ErrorAction SilentlyContinue
if (-not $ev) { "no Memory Diagnostic result in the last $Days days"; exit 1 }
$ev | Sort-Object TimeCreated | ForEach-Object { '{0}  id {1}  {2}' -f $_.TimeCreated.ToString('yyyy-MM-dd HH:mm'), $_.Id, ($_.Message -replace '\s+', ' ').Trim() }
