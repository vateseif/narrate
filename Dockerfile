# Headless demo of NARRATE (IROS 2024): language -> optimisation -> MPC in PyBullet.
#
#   docker build -t osrr/vateseif__narrate:demo .
#   docker run --rm osrr/vateseif__narrate:demo                      # six tasks, no LLM, CPU only
#   docker run --rm -v "$PWD/out:/out" -e DEMO_OUT=/out \
#       --user "$(id -u):$(id -g)" osrr/vateseif__narrate:demo       # keep results and pictures
#
# The paper uses GPT-4 (paid API). The default demo sends no LLM request: it feeds
# recorded (Clean) and hand-written (other tasks) answers to the unchanged MPC code.
# docker/run_llm.sh runs the two LLM stages with a free local model instead.
FROM python:3.9-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl libgl1 libglib2.0-0 libegl1 libgomp1 libvulkan1 libxext6 \
 && rm -rf /var/lib/apt/lists/*

# requirements.txt is mostly unpinned: resolve it as of the last upstream commit (July 2024).
RUN pip install --no-cache-dir uv==0.5.11
ENV UV_SYSTEM_PYTHON=1 UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300
COPY requirements.txt /tmp/requirements.txt
# Simulator fork named in requirements.txt, as a tarball at a fixed commit (the git history is 500 MB).
ARG PANDA_GYM_COMMIT=a8efb17ac271a08a531a018a83f372a6212d42af
RUN curl -fsSL --retry 8 --retry-all-errors -o /tmp/panda.tar.gz \
      "https://codeload.github.com/vateseif/Safe-panda-gym/tar.gz/${PANDA_GYM_COMMIT}" \
 && mkdir /opt/panda_gym && tar xzf /tmp/panda.tar.gz -C /opt/panda_gym --strip-components=1 \
 && rm -rf /tmp/panda.tar.gz /opt/panda_gym/docs \
 && grep -v Safe-panda-gym /tmp/requirements.txt > /tmp/req.txt \
 && uv pip install --exclude-newer 2024-07-24 -r /tmp/req.txt /opt/panda_gym "numpy<2" "setuptools<70"

# llm.py loads the GPT-4 tokenizer at import time: cache it for offline runs.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN python -c "import tiktoken; tiktoken.encoding_for_model('gpt-4')" && chmod -R a+rX /opt/tiktoken

# Local model server, used only by docker/run_llm.sh (Vulkan build: NVIDIA/AMD/Intel GPU, or CPU).
ARG LLAMA_CPP=b13636
RUN mkdir /opt/llama && curl -fsSL --retry 8 --retry-all-errors \
      "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP}/llama-${LLAMA_CPP}-bin-ubuntu-vulkan-x64.tar.gz" \
    | tar xz -C /opt/llama --strip-components=1 \
 && mkdir -p /etc/vulkan/icd.d \
 && echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.3"}}' \
      > /etc/vulkan/icd.d/nvidia_icd.json

COPY . /opt/narrate
# core.py reads this file at import time. It is a placeholder, not a key.
RUN mkdir -p /opt/narrate/keys && echo "no-key" > /opt/narrate/keys/gpt4.key \
 && useradd -m narrate
ENV PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp OMP_NUM_THREADS=2
WORKDIR /opt/narrate
USER narrate
CMD ["python", "docker/narrate_demo.py"]
