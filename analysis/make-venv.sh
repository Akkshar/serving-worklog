#!/usr/bin/env bash
# #7 serving worklog: the analysis venv for plots (approved 2026-12-05, ~26 MB from PyPI). Separate from the frozen
# benchmark venvs (.venv-vllm, .venv-sglang), which stay untouched. numpy is pinned to the frozen venvs' 2.3.5 so
# tables and plots use the same numpy. Writes env/freeze-analysis.txt.
set -euo pipefail
UV=~/.local/bin/uv
R="$HOME/serving-worklog"
cd "$R"
[ -e .venv-analysis ] && { echo ".venv-analysis already exists"; exit 2; }
$UV venv -q --python /usr/bin/python3 .venv-analysis
$UV pip install --python .venv-analysis/bin/python "matplotlib==3.11.2" "numpy==2.3.5"
$UV pip freeze --python .venv-analysis/bin/python > env/freeze-analysis.txt
cat env/freeze-analysis.txt
.venv-analysis/bin/python -c "import matplotlib, numpy; print('matplotlib', matplotlib.__version__, 'numpy', numpy.__version__, 'backend', matplotlib.get_backend())"
