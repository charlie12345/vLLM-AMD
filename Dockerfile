# SPDX-License-Identifier: Apache-2.0
# 3-layer Docker image for AMD Strix Halo / Gorgon Halo (gfx1151) + dual-USB4 TP=2.
#
# Layer ordering keeps updates tiny (~15 MB pull) when vllm-strix changes:
#   Layer 1 (rare):  Ubuntu 24.04 + AMD TheRock gfx1151 ROCm SDK + PyTorch ROCm
#   Layer 2 (occasional): Stock upstream vLLM + optional vLLM-ERNIE
#   Layer 3 (frequent, ~15 MB): vllm-strix plugin + natively compiled gfx1151 _C.so
#
# Build:
#   docker build -t ghcr.io/charlie12345/vllm-amd:gfx1151 .
#
# Update only vllm-strix (reuses Layers 1 & 2 from cache in seconds):
#   docker build -t ghcr.io/charlie12345/vllm-amd:gfx1151 .

FROM ubuntu:24.04 AS base

ARG DEBIAN_FRONTEND=noninteractive
ARG ROCM_INDEX_URL=https://rocm.nightlies.amd.com/v2/gfx1151/
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_REF=main
ARG INSTALL_VLLM_ERNIE=1

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_ROCM_ARCH=gfx1151 \
    VLLM_TARGET_DEVICE=rocm \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    VENV=/opt/venv

# --- Layer 1: System tools + Python 3.12 + AMD gfx1151 ROCm SDK + PyTorch ROCm ---
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake curl git iproute2 libnuma1 \
      ninja-build pkg-config python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv venv --python python3.12 "$VENV"

ENV PATH="$VENV/bin:/usr/local/bin:/usr/bin:/bin"

RUN uv pip install --python "$VENV/bin/python" --prerelease=allow \
      --index-url "$ROCM_INDEX_URL" \
      --extra-index-url https://pypi.org/simple \
      "rocm[libraries,devel]" \
      torch torchvision torchaudio \
    && uv pip install --python "$VENV/bin/python" \
      cmake ninja pybind11 packaging wheel setuptools huggingface_hub hf_transfer

# Expose TheRock bundled ROCm SDK binaries & bitcode to hipcc / CMake / runtime
RUN ROCM_DEVEL="$("$VENV/bin/python" -c 'import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))')" \
    && ROCM_CORE="$("$VENV/bin/python" -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')" \
    && ln -sfn "$ROCM_DEVEL" /opt/rocm-devel \
    && ln -sfn "$ROCM_CORE" /opt/rocm-core

ENV ROCM_PATH=/opt/rocm-devel \
    HIP_PATH=/opt/rocm-devel \
    HIP_DEVICE_LIB_PATH=/opt/rocm-devel/lib/llvm/amdgcn/bitcode \
    PATH="/opt/rocm-devel/bin:/opt/rocm-devel/lib/llvm/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin"

# --- Layer 2: Stock upstream vLLM (easy 1-line VLLM_REF bump for mainstream updates) ---
RUN git clone --depth 1 --branch "$VLLM_REF" "$VLLM_REPO" /opt/vllm \
    && cd /opt/vllm \
    && uv pip install --python "$VENV/bin/python" --no-build-isolation \
         -r requirements/rocm.txt \
    && VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1151 \
       uv pip install --python "$VENV/bin/python" --no-build-isolation --no-deps . \
    && rm -rf /opt/vllm/.git /opt/vllm/build

# Optional pure-Python Baidu ERNIE-5.5 model package (bridged onto ROCm/gfx1151 by vllm_strix.ernie55)
RUN if [ "$INSTALL_VLLM_ERNIE" = "1" ]; then \
      git clone --depth 1 https://github.com/baidu/vLLM-ERNIE.git /opt/vllm-ernie \
      && uv pip install --python "$VENV/bin/python" --no-deps -e /opt/vllm-ernie \
      && rm -rf /opt/vllm-ernie/.git; \
    fi

# --- Layer 3 (~15 MB): vllm-strix plugin + native gfx1151 HIP/USB4 extension ---
WORKDIR /opt/vllm-strix
COPY . /opt/vllm-strix

RUN rm -rf /opt/vllm-strix/build \
    && cmake -B /opt/vllm-strix/build -G Ninja \
      -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
      -DROCM_SDK_DEVEL=/opt/rocm-devel \
      -DROCM_SDK_CORE=/opt/rocm-core \
      -DPython3_EXECUTABLE="$VENV/bin/python" \
      -Dpybind11_DIR="$("$VENV/bin/python" -m pybind11 --cmakedir)" \
    && cmake --build /opt/vllm-strix/build --target _C -j"$(nproc)" \
    && uv pip install --python "$VENV/bin/python" --no-deps -e /opt/vllm-strix \
    && "$VENV/bin/python" -c "import vllm_strix, vllm_strix._C; print('vllm-strix gfx1151 OK')" \
    && chmod +x /opt/vllm-strix/docker/entrypoint.py /opt/vllm-strix/scripts/strix_usb4_sync.py

EXPOSE 8080
ENTRYPOINT ["python3", "/opt/vllm-strix/docker/entrypoint.py"]
