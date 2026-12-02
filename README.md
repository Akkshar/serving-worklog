# Serving on 8 GB: vLLM vs SGLang on an RTX 3070 Ti Laptop

**Status: measurement protocol v1 frozen. No results yet.**

| Path | What |
|---|---|
| `PROTOCOL.md` | The measurement protocol, frozen at v1 before any result |
| `docs/step0-log.md` | Environment check: every step-0 number in the protocol comes from here |
| `bench/` | Benchmark harness: shared client, one-run script, frozen server flags, validity checker, native-client cross-check |
| `win/` | Windows-side scripts (run wrapper, GPU memory logger, spill probes) |
| `env/` | Frozen environment: `env.json`, package lists, help dumps |
| `step0/`, `logs/` | Step-0 scripts and their logs |
| `data/raw/` | Benchmark runs (after v1 only). Never edited |
