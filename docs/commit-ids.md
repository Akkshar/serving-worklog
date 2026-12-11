# Commit IDs before the e-mail rewrite

Before this repo was first published, the e-mail address on its first 31 commits was changed
to a GitHub no-reply address (`git filter-branch --env-filter`, author and committer e-mail only). Nothing else
changed: every commit kept its tree (its files, byte for byte), its author and committer dates and its message,
and each `protocol-v*` tag moved to the rewritten commit. So every commit ID changed. Text written before then
(`docs/step0-log.md`, `PROTOCOL.md`, `diag/commit-*.sh`, `data/derived/MANIFEST.json`) cites the old IDs; this
table maps them. `git rev-parse <new>^{tree}` shows a commit's tree.

| Old ID | New ID | Tree | Author date | Tag | Subject |
|---|---|---|---|---|---|
| `d8aea58` | `17f0221` | `6ac28fd` | 2026-12-02 20:44 +0000 | `protocol-v1` | Freeze measurement protocol v1 |
| `82c6c13` | `b05ca0d` | `07264e6` | 2026-12-05 05:55 +0000 |  | Add post-freeze run tooling |
| `ac79e36` | `9000974` | `7ae2ec2` | 2026-12-05 05:55 +0000 | `protocol-v1.1` | PROTOCOL v1.1: expire pooled client connections after 2 s idle |
| `51a82c6` | `c8ed0cd` | `48f4846` | 2026-12-05 06:16 +0000 |  | Add E1 and E2 raw data and their run order |
| `b8810ba` | `01fe846` | `a2464ef` | 2026-12-05 06:49 +0000 | `protocol-v1.2` | PROTOCOL v1.2: E1's roofline counts the weight bytes a decode step reads |
| `915cb2c` | `12eaa40` | `3aa4dbf` | 2026-12-05 06:50 +0000 |  | Add analysis v0 outputs for E1 and E2 |
| `eddd90f` | `30b36bb` | `89f2cb6` | 2026-12-05 13:19 +0000 |  | Pre-register E3: open-loop rates picked from E2, and the run order |
| `af67d03` | `5dac3ec` | `455dbf4` | 2026-12-06 13:14 +0000 |  | Add E3 raw data: 24 VALID open-loop runs |
| `77e159f` | `6d77243` | `656ac59` | 2026-12-06 13:14 +0000 |  | E3 analysis: goodput at the SLO over the open-loop sweep, and the E3 run tooling |
| `a50ebbb` | `90b3c02` | `2208679` | 2026-12-06 13:14 +0000 |  | Add E3 analysis outputs |
| `ee11d85` | `7ffbbc1` | `22752d9` | 2026-12-06 13:44 +0000 |  | Pre-register E0: 20 chat prompts, the client and runner, and the match rule |
| `835344b` | `b031a9b` | `852d223` | 2026-12-06 14:14 +0000 |  | Add E0 raw data: 4 complete runs, and the runner's resume fix |
| `7e4ce04` | `5cdbe6d` | `719506c` | 2026-12-06 14:15 +0000 |  | Add E0 analysis outputs |
| `dea919e` | `0f70482` | `11f3fcc` | 2026-12-07 12:20 +0000 | `protocol-v1.3` | PROTOCOL v1.3: pre-register E4 (server knobs) and E5 (prefix caching) |
| `5820ea2` | `d5147e9` | `c6e5e9b` | 2026-12-08 16:16 +0000 |  | Add E4 and E5 raw data: 43 VALID runs, 14 INVALID, 1 stopped |
| `49469fa` | `d5246ce` | `16426cd` | 2026-12-08 16:16 +0000 |  | E4 and E5 analysis, and the E4/E5 run tooling |
| `7d1be11` | `944c587` | `949a637` | 2026-12-08 16:16 +0000 |  | Add E4 and E5 analysis outputs |
| `a4a189d` | `581e013` | `b43a4b0` | 2026-12-09 14:23 +0000 | `protocol-v1.4` | PROTOCOL v1.4: pre-register #7 part 2 on one MI300X |
| `78df918` | `a0eae54` | `f85d5ca` | 2026-12-10 14:09 +0000 | `protocol-v1.5` | PROTOCOL v1.5: pre-register E6 (where time goes) |
| `015eb89` | `da2d350` | `0724efe` | 2026-12-10 14:10 +0000 | `protocol-v1.6` | PROTOCOL v1.6: pre-register E7 (does an 8B model fit?) |
| `291eeef` | `079a592` | `4c7a1d4` | 2026-12-10 14:24 +0000 |  | Add the vLLM chunk-4096 re-run's raw data: 4 INVALID runs, 1 gate stop |
| `37fbc08` | `f215b4f` | `af315d2` | 2026-12-10 14:24 +0000 |  | The chunk-4096 re-run's order, watcher and preview hashes |
| `0589c36` | `0335c64` | `093792a` | 2026-12-10 14:25 +0000 |  | Rebuild the analysis outputs with the chunk-4096 re-run |
| `7745fd5` | `56b1f0a` | `7fd00a7` | 2026-12-10 19:23 +0000 |  | Add E6's raw data: where the time goes, 8 cells VALID |
| `1398b0a` | `832e1fb` | `2224319` | 2026-12-10 19:23 +0000 |  | E6's launcher, idle watcher and preview hashes; fix run-order.ps1's resume key |
| `36856a3` | `40a2602` | `06e8057` | 2026-12-10 19:25 +0000 |  | Build E6's tables: where the time goes |
| `e6c2516` | `2ca9718` | `70002dd` | 2026-12-11 04:09 +0000 |  | Add E7's raw data: does the 8B fit? 37 runs, 21 VALID |
| `e97cdee` | `8cade28` | `b8cc45c` | 2026-12-11 04:09 +0000 |  | E7's points order, launcher, idle watcher and preview hashes; collect.py skips runs that never served |
| `2770dba` | `a7d8c32` | `1a32885` | 2026-12-11 04:11 +0000 |  | Build E7's tables: does the 8B fit? |
| `b589905` | `b0ab454` | `057bc0b` | 2026-12-11 18:35 +0000 |  | Harness scripts find their paths themselves, so a clone can run them |
| `40d9a17` | `96ba23a` | `f4b63ec` | 2026-12-11 18:38 +0000 |  | Rebuild the tables with the path-free analysis/run.sh |
