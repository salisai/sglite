#!/usr/bin/env bash
set -e
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv venv --python 3.12
source .venv/bin/activate
uv pip install --prerelease=allow sglang
python -c "import sglang; print(sglang.__version__)"