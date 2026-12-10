# Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop

**Status: measurement protocol v1.6** (v1 frozen 2026-12-03; v1.1 changes only the client's connection pool, v1.2
only how E1's roofline counts weight bytes, v1.3 fixes E4's and E5's knobs, order and analysis rules before their
data and records the environment changes found on 2026-12-07, v1.4 fixes part 2 (the same study on one MI300X)
before any of its data, v1.5 fixes E6 (where a step's time goes, from traces) before any of its data, v1.6 fixes
E7 (does an 8B model fit, and with what changes) before any of its data; see `PROTOCOL.md` section 13). E1 and E2 were measured with the v1
client. Analysis v0: tables in `data/derived/` and charts in `docs/img/`, rebuilt from `data/raw` by
`analysis/run.sh`.

| Path | What |
|---|---|
| `PROTOCOL.md` | The measurement protocol: frozen at v1 before any result, then changed only by numbered versions (section 13) |
| `docs/step0-log.md` | Environment check and run log: every step-0 number in the protocol comes from here |
| `bench/` | Benchmark harness: shared client, one-run script, frozen server flags, validity checker, native-client cross-check, order helpers |
| `win/` | Windows-side scripts (run wrapper, order runner with rest step, GPU memory logger, spill probes, ASUS settings snapshot) |
| `env/` | Frozen environment: `env.json`, package lists, help dumps, Armoury Crate / ASUS settings snapshots, analysis venv freeze |
| `diag/` | Diagnostics: the v1.1 keep-alive investigation and its tests, cooldown-gate and P-state checks, commit scripts |
| `step0/`, `logs/` | Step-0 scripts and their logs |
| `runs/` | Pre-registered run orders |
| `data/raw/` | Benchmark runs (after v1 only). Never edited |
| `analysis/` | Scripts that build `data/derived/` and `docs/img/` from `data/raw/` (`run.sh` runs them all) |
| `data/derived/` | Tables per point, run and cell, `e1.md` / `e2.md` summaries, and `MANIFEST.json` (commit and hashes) |
| `docs/img/` | Charts, drawn from `data/derived/` only |
