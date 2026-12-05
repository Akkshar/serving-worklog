$roots = 'HKLM:\SOFTWARE\ASUS','HKCU:\SOFTWARE\ASUS','HKLM:\SOFTWARE\WOW6432Node\ASUS'
foreach ($r in $roots) { if (Test-Path $r) { "== $r"; (Get-ChildItem $r -ErrorAction SilentlyContinue).PSChildName -join ', ' } }
"--- values matching mode/fan/gpu/throttle"
$out = foreach ($r in $roots) {
  if (-not (Test-Path $r)) { continue }
  foreach ($k in (Get-ChildItem $r -Recurse -ErrorAction SilentlyContinue)) {
    try { $p = Get-ItemProperty $k.PSPath -ErrorAction Stop } catch { continue }
    foreach ($n in $p.PSObject.Properties.Name) {
      if ($n -match 'mode|fan|gpu|throttle|gear|operat|eco|mux|perf|scenario' -and $n -notmatch '^PS') {
        '{0} :: {1} = {2}' -f ($k.Name -replace '^HKEY_LOCAL_MACHINE','HKLM' -replace '^HKEY_CURRENT_USER','HKCU'), $n, $p.$n
      }
    }
  }
}
$out | Select-Object -First 80
