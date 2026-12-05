# #7 serving worklog: raw snapshot of the ASUS / Armoury Crate settings that matter for a benchmark session
# (operating mode, fan, GPU mode records), read from the registry. Read-only. Values are written verbatim;
# only SelectedMode is decoded, and only because a screenshot confirmed it (see env/armoury-crate-2026-12-03.md).
# Run once before a session and once after it: identical files mean the settings did not change in between.
# Usage: pwsh -File asus-settings.ps1 -Out C:\...\GPU\env\asus-settings-<stamp>.txt
param([Parameter(Mandatory)][string]$Out)
$keys = @(
  'HKLM:\SOFTWARE\ASUS\Armoury Crate Service\ThrottlePlugin',
  'HKLM:\SOFTWARE\ASUS\Armoury Crate Service\SystemFeature',
  'HKLM:\SOFTWARE\ASUS\ASUS System Control Interface\AsusOptimization\ASUS Keyboard Hotkeys',
  'HKLM:\SOFTWARE\ASUS\ASUS System Control Interface\AsusOptimization\ScreenXpert'
)
$lines = foreach ($root in $keys) {
  if (-not (Test-Path $root)) { "MISSING $root"; continue }
  foreach ($k in @(Get-Item $root) + @(Get-ChildItem $root -Recurse -ErrorAction SilentlyContinue)) {
    try { $p = Get-ItemProperty $k.PSPath -ErrorAction Stop } catch { continue }
    foreach ($n in ($p.PSObject.Properties.Name | Where-Object { $_ -notmatch '^PS' } | Sort-Object)) {
      $v = $p.$n
      if ($v -is [byte[]]) { $v = 'bytes:' + [Convert]::ToHexString($v) }
      elseif ($v -is [array]) { $v = 'list:' + ($v -join '|') }
      if ($n -match 'Date|Time|Count|Prompt') { continue }   # usage counters and timestamps change on their own
      '{0} :: {1} = {2}' -f ($k.Name -replace '^HKEY_LOCAL_MACHINE', 'HKLM'), $n, $v
    }
  }
}
$hdr = "# ASUS settings snapshot $(Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'); AC=$((Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus -ErrorAction SilentlyContinue).PowerOnline)"
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
@($hdr) + $lines | Set-Content -Path $Out -Encoding utf8
"wrote $Out ($($lines.Count) values)"
