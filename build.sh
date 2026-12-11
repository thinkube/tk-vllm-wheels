#!/bin/bash
# Copyright 2025 Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

# Build vLLM wheel for DGX Spark GB10 (ARM64, sm_121)
# Run on: DGX Spark GB10 (ARM64/aarch64)
#
# Usage: ./build.sh [version] [--force] [--existing-torch]
#   version: vLLM version tag, or the full hash of a commit of vLLM's main
#       branch (default: $DEFAULT_VLLM_VERSION)
#   --force: rebuild all components from scratch
#   --existing-torch: build against the PyTorch already installed in this
#       environment instead of installing PyTorch from PyTorch's CUDA index;
#       on amd64 as well, where the wheel covers Ampere to Blackwell.
#       For NVIDIA's PyTorch containers (nvcr.io/nvidia/pytorch), whose
#       PyTorch is a build of its own: a wheel built on PyTorch's index does
#       not import there. The venv then sees the environment's packages, the
#       CUDA toolkit is the environment's, and system packages are not
#       installed (the container has the compilers; cmake and ninja come
#       from pip). A PyTorch 2.11 build without register_opaque_type's hoist
#       keyword (NVIDIA 26.03) gets vLLM's one call to it patched to try
#       without.

set -euo pipefail

DEFAULT_VLLM_VERSION="5799338f25e53178765f3878425e29b81eedd6ad"

VLLM_VERSION="$DEFAULT_VLLM_VERSION"
FORCE_REBUILD=false
EXISTING_TORCH=false
for arg in "$@"; do
    case "$arg" in
        --force) FORCE_REBUILD=true ;;
        --existing-torch) EXISTING_TORCH=true ;;
        --*) echo "unknown option: $arg" >&2; exit 2 ;;
        *) VLLM_VERSION="$arg" ;;
    esac
done

BUILD_DIR="/tmp/tk-vllm-build"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST_DIR="${SCRIPT_DIR}/dist"

echo "=== Building vLLM ${VLLM_VERSION} wheel for DGX Spark GB10 ==="
echo "Build directory: ${BUILD_DIR}"
echo "Output: ${DIST_DIR}"
echo "PyTorch: $([ "$EXISTING_TORCH" = true ] && echo "the environment's" || echo "the version vLLM ${VLLM_VERSION} pins, from PyTorch's CUDA 13.0 index")"
echo ""

ARCH="$(uname -m)"
if [ "$ARCH" != "aarch64" ] && [ "$EXISTING_TORCH" = false ]; then
    echo "ERROR: This script must run on ARM64 (aarch64); on another architecture give --existing-torch"
    exit 1
fi

if [ "$FORCE_REBUILD" = true ] && [ -d "${BUILD_DIR}" ]; then
    echo "Removing previous build directory (--force)..."
    rm -rf "${BUILD_DIR}"
fi

mkdir -p "${BUILD_DIR}" "${DIST_DIR}"
cd "${BUILD_DIR}"

# System dependencies: on a machine of your own. In a container that already
# holds the compilers (--existing-torch), only what NVIDIA's PyTorch container
# lacks: elfutils' libdwfl headers, which DeepGEMM's deep_jit includes (vLLM's
# own build image installs elfutils-devel).
if [ "$EXISTING_TORCH" = true ] && [ ! -f /usr/include/elfutils/libdwfl.h ]; then
    echo ""
    echo "=== Installing libdw-dev (elfutils/libdwfl.h, for DeepGEMM) ==="
    if [ "$(id -u)" -ne 0 ]; then
        echo "ERROR: elfutils/libdwfl.h is missing and this build does not run as root; install libdw-dev in the container"
        exit 1
    fi
    apt-get update
    apt-get install -y --no-install-recommends libdw-dev
fi
if [ "$EXISTING_TORCH" = false ]; then
    echo ""
    echo "=== Installing system dependencies ==="
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
        git \
        build-essential \
        ninja-build \
        cmake \
        libdw-dev \
        wget \
        curl
fi

# Virtual environment
if [ "$EXISTING_TORCH" = true ]; then
    # The environment's packages, PyTorch among them, stay visible
    if [ ! -d "${BUILD_DIR}/venv" ] || [ "$FORCE_REBUILD" = true ]; then
        echo ""
        echo "=== Creating virtual environment on the environment's packages ==="
        python3 -m venv --system-site-packages "${BUILD_DIR}/venv"
    fi
    source "${BUILD_DIR}/venv/bin/activate"
    PIP="pip install"
else
    if ! command -v uv &>/dev/null; then
        echo ""
        echo "=== Installing uv ==="
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH="$HOME/.local/bin:$PATH"
    if [ ! -d "${BUILD_DIR}/venv" ] || [ "$FORCE_REBUILD" = true ]; then
        echo ""
        echo "=== Creating virtual environment ==="
        uv venv --python 3.12 "${BUILD_DIR}/venv"
    fi
    source "${BUILD_DIR}/venv/bin/activate"
    uv pip install pip
    PIP="uv pip install"
fi

# Environment
if [ "$EXISTING_TORCH" = true ]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
else
    export CUDA_HOME=/usr/local/cuda-13.0
fi
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
# The GPUs the wheel is compiled for. On arm64 the GB10 only, whatever the
# environment says (NVIDIA's containers set a list without 12.1a). On amd64,
# the environment's TORCH_CUDA_ARCH_LIST when set (NVIDIA's containers set
# 7.5 to 12.0+PTX, the GPUs their PyTorch is built for), else Ampere to Blackwell.
if [ "$ARCH" = "aarch64" ]; then
    export TORCH_CUDA_ARCH_LIST="12.1a"
elif [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0"
fi
echo "GPU architectures: ${TORCH_CUDA_ARCH_LIST}"
export VLLM_TARGET_DEVICE=cuda

# The PyTorch each vLLM release pins (its requirements' torch==); the wheel is
# built against it, and vllm-base installs the same version. With
# --existing-torch the environment's PyTorch must be of the same minor
# version: NVIDIA's container for it is chosen by that (26.03 has 2.11,
# 26.06/26.07 2.13, 26.08/26.09 2.14).
case "${VLLM_VERSION}" in
    v0.22.1|v0.23.0) PYTORCH_VERSION="2.11.0" ;;
    v0.31.0|v0.32.0) PYTORCH_VERSION="2.13.0" ;;
    v0.35.0) PYTORCH_VERSION="2.14.0" ;;
    # main after Qwen 4 (qwen4_moe, #71659): the commit vllm-base serves
    5799338f25e53178765f3878425e29b81eedd6ad) PYTORCH_VERSION="2.14.0" ;;
    *)
        echo "ERROR: no PyTorch version recorded for vLLM ${VLLM_VERSION}; add it to build.sh (vLLM's torch== requirement)"
        exit 1
        ;;
esac
PYTORCH_MINOR="${PYTORCH_VERSION%.*}"
if [ "$EXISTING_TORCH" = true ]; then
    echo ""
    echo "=== Using the environment's PyTorch ==="
    python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')"
    if ! python -c "import torch; assert torch.__version__.startswith('${PYTORCH_MINOR}.')"; then
        echo "ERROR: vLLM ${VLLM_VERSION} pins PyTorch ${PYTORCH_VERSION}; this environment's PyTorch is another minor version. Use the NVIDIA container that ships PyTorch ${PYTORCH_MINOR}."
        exit 1
    fi
elif python -c "import torch; assert torch.__version__.startswith('${PYTORCH_VERSION}')" 2>/dev/null && [ "$FORCE_REBUILD" = false ]; then
    echo ""
    echo "=== PyTorch ${PYTORCH_VERSION}+cu130 already installed, skipping ==="
else
    echo ""
    echo "=== Installing PyTorch ${PYTORCH_VERSION} ==="
    uv pip install \
        "torch==${PYTORCH_VERSION}" \
        --index-url https://download.pytorch.org/whl/cu130
fi

# Build dependencies (from vLLM's requirements/build.txt)
echo ""
echo "=== Installing build dependencies ==="
$PIP \
    "cmake>=3.26.1" \
    ninja \
    "packaging>=24.2" \
    wheel \
    "setuptools>=77.0.3,<81.0.0" \
    "setuptools-scm>=8" \
    "jinja2>=3.1.6" \
    regex \
    build \
    "protobuf>=5.29.6"

# Clone vLLM
echo ""
echo "=== Cloning vLLM ${VLLM_VERSION} ==="
if [ -d "${BUILD_DIR}/vllm" ]; then
    rm -rf "${BUILD_DIR}/vllm"
fi
if [[ "${VLLM_VERSION}" =~ ^[0-9a-f]{40}$ ]]; then
    # A commit of vLLM's main branch, for a model no release serves yet. The
    # history and tags are fetched so that setuptools-scm gives the wheel the
    # same version string as vLLM's own wheel of that commit.
    git clone --filter=blob:none https://github.com/vllm-project/vllm.git
    cd vllm
    git checkout --detach "${VLLM_VERSION}"
else
    git clone --depth 1 --branch "${VLLM_VERSION}" \
        https://github.com/vllm-project/vllm.git
    cd vllm
fi

# No patches needed for sm_121 — support is upstream since v0.19.0 (PR #38126).
# A PyTorch build without register_opaque_type's hoist keyword gets vLLM's
# one call to it (vllm/utils/torch_utils.py) made to try without.
if ! python - <<'EOF'
import inspect
from torch._library.opaque_object import register_opaque_type
raise SystemExit(0 if "hoist" in inspect.signature(register_opaque_type).parameters else 1)
EOF
then
    echo ""
    echo "=== Patching: this PyTorch's register_opaque_type has no hoist keyword ==="
    python - <<'EOF'
path = "vllm/utils/torch_utils.py"
s = open(path).read()
old = 'register_opaque_type(LayerName, typ="value", hoist=True)'
new = ('try:\n        register_opaque_type(LayerName, typ="value", hoist=True)\n'
       '    except TypeError:  # a PyTorch build without the hoist keyword\n'
       '        register_opaque_type(LayerName, typ="value")')
assert s.count(old) == 1, f"{path}: the register_opaque_type call is not where this patch expects it"
open(path, "w").write(s.replace(old, new))
EOF
    git diff > "${DIST_DIR}/patch-hoist.diff"
fi

# vLLM's FlashAttention 2 is compiled for "8.0+PTX" whatever the GPU list: sm_80
# code, which runs on sm_8x, and PTX for the rest. On the GB10 that PTX must be
# compiled by the driver, and a 580 driver refuses PTX from a newer CUDA
# ("the provided PTX was compiled with an unsupported toolchain"). The commit
# vLLM pins is cloned and its FA2 list given 12.0 as well: sm_120 code runs on
# the GB10's sm_121. The build uses that clone (VLLM_FLASH_ATTN_SRC_DIR).
FA_CMAKE=cmake/external_projects/vllm_flash_attn.cmake
FA_TAG="$(sed -n 's/^ *GIT_TAG *\([0-9a-f]\{40\}\).*/\1/p' "${FA_CMAKE}")"
if [ -z "${FA_TAG}" ]; then
    echo "ERROR: ${FA_CMAKE} pins no FlashAttention commit (GIT_TAG)"
    exit 1
fi
echo ""
echo "=== FlashAttention ${FA_TAG}: FA2 compiled for 8.0 and 12.0 ==="
rm -rf "${BUILD_DIR}/flash-attention"
git clone --filter=blob:none https://github.com/vllm-project/flash-attention.git "${BUILD_DIR}/flash-attention"
git -C "${BUILD_DIR}/flash-attention" checkout --detach "${FA_TAG}"
git -C "${BUILD_DIR}/flash-attention" submodule update --init --recursive --depth 1
python - "${BUILD_DIR}/flash-attention/CMakeLists.txt" <<'EOF'
import sys
path = sys.argv[1]
s = open(path).read()
old = 'cuda_archs_loose_intersection(FA2_ARCHS "8.0+PTX" "${CUDA_ARCHS}")'
new = 'cuda_archs_loose_intersection(FA2_ARCHS "8.0;12.0+PTX" "${CUDA_ARCHS}")'
assert s.count(old) == 1, f"{path}: the FA2 architecture list is not where this patch expects it"
open(path, "w").write(s.replace(old, new))
EOF
git -C "${BUILD_DIR}/flash-attention" diff > "${DIST_DIR}/patch-fa2-sm120.diff"
export VLLM_FLASH_ATTN_SRC_DIR="${BUILD_DIR}/flash-attention"

echo ""
echo "=== Preparing build ==="
# The script that removes vLLM's torch pin: at the top of the tree before
# vLLM #58572, under tools/ after it.
if [ -f tools/use_existing_torch.py ]; then
    python tools/use_existing_torch.py
elif [ -f use_existing_torch.py ]; then
    python use_existing_torch.py
else
    echo "ERROR: vLLM ${VLLM_VERSION} has no use_existing_torch.py at the top of the tree or under tools/"
    exit 1
fi
if [ -f requirements/build.txt ]; then
    pip install -r requirements/build.txt
elif [ -f requirements/build/cuda.txt ]; then
    pip install -r requirements/build/cuda.txt
fi

# vLLM with a Rust frontend (setuptools-rust in its build requirements)
# compiles it with the toolchain its rust-toolchain.toml names. NVIDIA's
# PyTorch containers have no Rust, so rustup installs that toolchain.
if [ -f rust/rust-toolchain.toml ] || [ -f rust-toolchain.toml ]; then
    TOOLCHAIN_FILE="$( [ -f rust/rust-toolchain.toml ] && echo rust/rust-toolchain.toml || echo rust-toolchain.toml )"
    RUST_CHANNEL="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "${TOOLCHAIN_FILE}")"
    if [ -z "${RUST_CHANNEL}" ]; then
        echo "ERROR: ${TOOLCHAIN_FILE} names no channel"
        exit 1
    fi
    export PATH="$HOME/.cargo/bin:$PATH"
    if ! rustup toolchain list 2>/dev/null | grep -q "^${RUST_CHANNEL}"; then
        echo ""
        echo "=== Installing Rust ${RUST_CHANNEL} (${TOOLCHAIN_FILE}) ==="
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
            sh -s -- -y --profile minimal --default-toolchain "${RUST_CHANNEL}"
    fi
    rustup default "${RUST_CHANNEL}"
    cargo --version
fi

# One compile job per free core, and no more jobs than the free memory holds
# at about 6 GB each (nvcc on vLLM's kernels): on a DGX Spark the memory is
# shared with the GPU and with everything else running on the node.
TOTAL_CORES=$(nproc)
CORE_JOBS=$(( TOTAL_CORES > 4 ? TOTAL_CORES - 2 : TOTAL_CORES ))
AVAILABLE_GB=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1048576 ))
MEMORY_JOBS=$(( AVAILABLE_GB / 6 ))
if [ "${MEMORY_JOBS}" -lt 1 ]; then
    echo "ERROR: ${AVAILABLE_GB} GB of memory available; a build needs at least 6 GB"
    exit 1
fi
MAX_JOBS=$(( CORE_JOBS < MEMORY_JOBS ? CORE_JOBS : MEMORY_JOBS ))
export MAX_JOBS

echo ""
echo "=== Building wheel (MAX_JOBS=${MAX_JOBS}: ${TOTAL_CORES} cores, ${AVAILABLE_GB} GB available; ~1-2 hours) ==="
pip wheel --no-build-isolation --no-deps --wheel-dir "${DIST_DIR}" .

echo ""
echo "=== Checking the wheel imports on this PyTorch ==="
pip install --no-deps "${DIST_DIR}"/vllm-*.whl
# from outside the source tree, so that the installed wheel is what imports
(cd / && python "${SCRIPT_DIR}/tools/check_wheel_import.py")
(cd / && python "${SCRIPT_DIR}/tools/check_fa2.py")

echo ""
echo "=== Generating checksums ==="
cd "${DIST_DIR}"
sha256sum vllm-*.whl > checksums.txt
cat checksums.txt
