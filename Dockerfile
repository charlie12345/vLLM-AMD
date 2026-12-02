# SPDX-License-Identifier: Apache-2.0
# Slim multi-stage Docker image for AMD Strix Halo / Gorgon Halo (gfx1151) + dual-USB4 TP=2.
#
# Multi-stage DAG drops the 5.4 GiB _rocm_sdk_devel compiler toolchain from the final
# runtime image (~2.5-3 GiB compressed pull) while keeping vllm-strix in its own ~15 MB
# top layer so plugin/kernel updates pull in ~2 seconds:
#
#   Stage 1 (base-builder):  ROCm SDK (devel+core) + PyTorch ROCm + upstream vLLM + vLLM-ERNIE
#   Stage 2 (venv-slim):     Strips 5.4 GiB _rocm_sdk_devel & caches, keeps 3.5 MB amdgcn bitcode
#   Stage 3 (strix-builder): Compiles vllm_strix/_C*.so for gfx1151 (fast ~10s rebuild)
#   Stage 4 (runtime):       Minimal Ubuntu 24.04 + slim /opt/venv + ~15 MB /opt/vllm-strix layer
#
# Build:
#   docker build -t ghcr.io/charlie12345/vllm-amd:gfx1151 .

# =============================================================================
# Stage 1: Full ROCm + PyTorch + upstream vLLM builder (cached across strix edits)
# =============================================================================
FROM ubuntu:24.04 AS base-builder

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
    VENV=/opt/venv

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake curl git libnuma1 \
      ninja-build pkg-config python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv venv --python python3.12 "$VENV"

ENV PATH="$VENV/bin:/usr/local/bin:/usr/bin:/bin"

# Install AMD TheRock gfx1151 ROCm SDK + PyTorch ROCm
RUN uv pip install --python "$VENV/bin/python" --prerelease=allow \
      --index-url "$ROCM_INDEX_URL" \
      --extra-index-url https://pypi.org/simple \
      "rocm[libraries,devel]" \
      torch torchvision torchaudio \
    && uv pip install --python "$VENV/bin/python" \
      cmake ninja pybind11 packaging wheel setuptools huggingface_hub hf_transfer

# Link ROCm SDK paths and preserve the 3.5 MB amdgcn bitcode for the slim runtime stage
RUN ROCM_DEVEL="$("$VENV/bin/python" -c 'import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))')" \
    && ROCM_CORE="$("$VENV/bin/python" -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')" \
    && ln -sfn "$ROCM_DEVEL" /opt/rocm-devel \
    && ln -sfn "$ROCM_CORE" /opt/rocm-core \
    && mkdir -p /opt/rocm-bitcode \
    && cp -a "$ROCM_DEVEL/lib/llvm/amdgcn/bitcode/." /opt/rocm-bitcode/

ENV ROCM_PATH=/opt/rocm-devel \
    HIP_PATH=/opt/rocm-devel \
    HIP_DEVICE_LIB_PATH=/opt/rocm-bitcode \
    PATH="/opt/rocm-devel/bin:/opt/rocm-devel/lib/llvm/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin"

# Build & install stock upstream vLLM (1-line VLLM_REF bump for mainstream updates)
RUN git clone --depth 1 --branch "$VLLM_REF" "$VLLM_REPO" /opt/vllm \
    && cd /opt/vllm \
    && uv pip install --python "$VENV/bin/python" --no-build-isolation \
         -r requirements/rocm.txt \
    && VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1151 \
       uv pip install --python "$VENV/bin/python" --no-build-isolation --no-deps . \
    && rm -rf /opt/vllm

# Optional pure-Python Baidu ERNIE-5.5 model package (bridged onto ROCm/gfx1151 by vllm_strix.ernie55)
RUN mkdir -p /opt/vllm-ernie \
    && if [ "$INSTALL_VLLM_ERNIE" = "1" ]; then \
      git clone --depth 1 https://github.com/baidu/vLLM-ERNIE.git /opt/vllm-ernie \
      && uv pip install --python "$VENV/bin/python" --no-deps -e /opt/vllm-ernie \
      && rm -rf /opt/vllm-ernie/.git; \
    fi

# =============================================================================
# Stage 2: Strip 5.4 GiB _rocm_sdk_devel & build-only tools from /opt/venv
# (Independent of vllm-strix source so this layer stays cached across plugin updates)
# =============================================================================
FROM base-builder AS venv-slim

RUN uv pip uninstall --python "$VENV/bin/python" rocm-sdk-devel cmake ninja 2>/dev/null || true \
    && rm -rf "$VENV"/lib/python3.12/site-packages/_rocm_sdk_devel \
              "$VENV"/lib/python3.12/site-packages/rocm_sdk_devel*.dist-info \
              /root/.cache/uv /root/.cache/pip \
    && find "$VENV" -type d -name "__pycache__" -prune -exec rm -rf {} +

# =============================================================================
# Stage 3: Compile vllm_strix/_C*.so natively for gfx1151 (fast ~10s rebuild)
# =============================================================================
FROM base-builder AS strix-builder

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
    && rm -rf /opt/vllm-strix/build \
    && chmod +x /opt/vllm-strix/docker/entrypoint.py \
                /opt/vllm-strix/scripts/strix_usb4_sync.py \
                /opt/vllm-strix/scripts/usb4_link_model.py \
                /opt/vllm-strix/scripts/usb4_setup.sh

# =============================================================================
# Stage 4: Slim Runtime Image (~2.5-3 GiB compressed; ~15 MB vllm-strix top layer)
# =============================================================================
FROM ubuntu:24.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_ROCM_ARCH=gfx1151 \
    HIP_DEVICE_LIB_PATH=/opt/rocm-bitcode \
    VENV=/opt/venv

# Minimal runtime deps (g++ + python3.12-dev kept for torch.compile / Inductor C++ wrappers)
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates g++ iproute2 libnuma1 python3.12 python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

# Layer B (cached across vllm-strix updates): slim Python venv + ROCm runtime + 3.5 MB bitcode
COPY --from=venv-slim /usr/local/bin/uv /usr/local/bin/uv
COPY --from=venv-slim /opt/venv /opt/venv
COPY --from=venv-slim /opt/rocm-bitcode /opt/rocm-bitcode
COPY --from=venv-slim /opt/vllm-ernie /opt/vllm-ernie

RUN ROCM_CORE="$("$VENV/bin/python" -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')" \
    && ln -sfn "$ROCM_CORE" /opt/rocm-core

ENV ROCM_PATH=/opt/rocm-core \
    HIP_PATH=/opt/rocm-core \
    PATH="$VENV/bin:/opt/rocm-core/bin:/usr/local/bin:/usr/bin:/bin"

# Layer C (~15 MB top layer): vllm-strix plugin + prebuilt gfx1151 _C*.so
WORKDIR /opt/vllm-strix
COPY --from=strix-builder /opt/vllm-strix /opt/vllm-strix

RUN uv pip install --python "$VENV/bin/python" --no-build-isolation --no-deps -e /opt/vllm-strix \
    && "$VENV/bin/python" -c "import vllm_strix, vllm_strix._C; print('vllm-strix slim gfx1151 runtime OK')"

EXPOSE 8080
ENTRYPOINT ["/opt/venv/bin/python", "/opt/vllm-strix/docker/entrypoint.py"]
