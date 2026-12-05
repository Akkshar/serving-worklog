# Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop

**Status: measurement protocol v1.1** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, see
`PROTOCOL.md` section 13). E1 and E2 were measured with the v1 client. No results yet.

| Path | What |
|---|---|
| `PROTOCOL.md` | The measurement protocol: frozen at v1 before any result, then changed only by numbered versions (section 13) |
| `docs/step0-log.md` | Environment check and run log: every step-0 number in the protocol comes from here |
| `bench/` | Benchmark harness: shared client, one-run script, frozen server flags, validity checker, native-client cross-check, order helpers |
| `win/` | Windows-side scripts (run wrapper, order runner with rest step, GPU memory logger, spill probes, ASUS settings snapshot) |
| `env/` | Frozen environment: `env.json`, package lists, help dumps, Armoury Crate / ASUS settings snapshots |
| `diag/` | Diagnostics: the v1.1 keep-alive investigation and its tests, cooldown-gate and P-state checks |
| `step0/`, `logs/` | Step-0 scripts and their logs |
| `data/raw/` | Benchmark runs (after v1 only). Never edited |
