#!/usr/bin/env bash
# Mirror the harness from the Windows working copy (OneDrive\Desktop\GPU\bench, where it is edited) into the repo
# (~/serving-worklog/bench, where it runs and is committed). run.ps1 calls this before every run, and run.json
# records each bench file's sha256, so every run says exactly which harness produced it.
set -euo pipefail
# The workspace is the folder above this script's bench/ (2026-12-10: no longer written in). In a clone there is no
# separate workspace: run.ps1 doesn't call this there, and run from the repo itself it copies nothing.
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [ "$SRC" = "$(cd "$HOME/serving-worklog" 2>/dev/null && pwd -P)" ]; then echo "sync.sh: run from the repo itself; nothing to copy"; exit 0; fi
mkdir -p "$HOME/serving-worklog/bench" "$HOME/serving-worklog/win"
cp -p "$SRC"/bench/*.py "$SRC"/bench/*.sh "$HOME/serving-worklog/bench/"
cp -p "$SRC"/{run.ps1,run-order.ps1,asus-settings.ps1,gpu-shared-mem.ps1,check-with-spill.ps1,ramp-with-spill.ps1} "$HOME/serving-worklog/win/"
chmod +x "$HOME/serving-worklog/bench/"*.sh "$HOME/serving-worklog/bench/"*.py
