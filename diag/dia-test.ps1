# Wait (up to 20 min) until no Dia process is running, then sample the GPU P-state every 10 s for 3 min.
$t0 = Get-Date
while (Get-Process -Name Dia -ErrorAction SilentlyContinue) {
  if (((Get-Date) - $t0).TotalMinutes -gt 20) { "Dia still running after 20 min; test not run"; exit 1 }
  Start-Sleep -Seconds 2
}
"Dia gone at $(Get-Date -Format HH:mm:ss)"
for ($i = 0; $i -lt 19; $i++) {
  "{0} {1}{2}" -f (Get-Date -Format HH:mm:ss), (& nvidia-smi --query-gpu=temperature.gpu,pstate,clocks.sm,clocks.mem --format=csv,noheader), $(if (Get-Process -Name Dia -ErrorAction SilentlyContinue) { '  (Dia running again)' } else { '' })
  Start-Sleep -Seconds 10
}
