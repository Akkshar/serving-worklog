#!/usr/bin/env bash
# Repeat the fast tests (reuse, closed) three times to see their run-to-run spread. No end-to-end run.
REPEAT=3 SKIP_E2E=1 bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/keepalive/run-tests.sh --tests reuse,closed --n 300
