#!/bin/bash
# Whole NARRATE pipeline (Task Planner + Optimization Designer + MPC) with a free local language
# model instead of GPT-4: starts a llama.cpp server and points the upstream HTTP requests at it.
#
#   docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v "$PWD/models:/models" \
#       osrr/vateseif__narrate:demo docker/run_llm.sh
#
# MODEL_FILE is downloaded into /models on first use (3.8 GB). Without a GPU, llama.cpp uses the CPU.
set -euo pipefail
MODEL_FILE="${MODEL_FILE:-qwen2.5-coder-7b-instruct-q3_k_m.gguf}"
MODEL_URL="${MODEL_URL:-https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/$MODEL_FILE}"
if [ ! -f "/models/$MODEL_FILE" ]; then
  curl -fL --retry 20 --retry-all-errors -C - -o "/models/$MODEL_FILE.part" "$MODEL_URL"
  mv "/models/$MODEL_FILE.part" "/models/$MODEL_FILE"
fi
LOG="${DEMO_OUT:-$(mktemp -d)}/llama_server.log"
/opt/llama/llama-server -m "/models/$MODEL_FILE" --host 127.0.0.1 --port 8081 \
  -c 8192 -np 1 -ngl "${GPU_LAYERS:-99}" > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
for _ in $(seq 300); do
  curl -fs http://127.0.0.1:8081/health > /dev/null && break
  kill -0 "$SERVER" || { tail -20 "$LOG"; exit 1; }
  sleep 1
done
export DEMO_LLM_URL=http://127.0.0.1:8081
export DEMO_MODES="${DEMO_MODES:-constraints}" DEMO_SCENES="${DEMO_SCENES:-2}"
python docker/narrate_demo.py
