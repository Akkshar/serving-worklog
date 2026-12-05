$RestTargetC = 47; $RestPollS = 30; $RestMaxS = 2700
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
Wait-GpuRest
