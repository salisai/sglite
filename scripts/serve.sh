#!/usr/bin/env bash
source .venv/bin/activate
python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 30000 --mem-fraction-static 0.6 --context-length 8192