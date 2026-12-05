#!/usr/bin/env bash
cd ~/serving-worklog || exit 1
echo "--- idle-check logs"
ls logs | grep -i idle
for f in $(ls logs | grep -i idle); do echo "== $f"; head -c 1500 "logs/$f"; echo; done
echo "--- first 3 telemetry rows of each evening test run (taken right after the gate, before the server starts)"
for d in data/test/*/; do echo "== $(basename "$d")"; head -n 4 "$d/telemetry.csv" 2>/dev/null; done
