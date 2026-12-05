#!/usr/bin/env bash
# Read-only: print aiohttp's connection-pool code (_cleanup, _get, _release) and the weakref_handle helper it uses
# to schedule _cleanup, from the vLLM venv.
F=$(~/serving-worklog/.venv-vllm/bin/python -I -c 'import aiohttp.connector as c; print(c.__file__)')
H=$(dirname "$F")/helpers.py
echo "$F"
sed -n '426,466p;732,790p' "$F" | cat -n | sed 's/^/  /'
echo "---- helpers.weakref_handle / calculate_timeout_when / ceil_timeout"
grep -n -E 'def weakref_handle|def calculate_timeout_when|def ceil_timeout' "$H"
awk '/^def weakref_handle\(/{p=1} /^def calculate_timeout_when\(/{p=1} p{print NR": "$0; n++} /^def ceil_timeout/{exit} n>60{exit}' "$H"
