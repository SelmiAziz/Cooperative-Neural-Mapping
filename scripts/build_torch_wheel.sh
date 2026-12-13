#!/usr/bin/env bash
# Builds the tiny-cuda-nn PyTorch bindings as a wheel, saves it, and installs it.
# Written for Google Colab, but works on any Linux machine with nvcc and a CUDA build of PyTorch.
#
# Usage:
#   bash build_torch_wheel.sh [WHEEL_DIR]
#
#   WHEEL_DIR  Where wheels are saved and looked up (default: ./wheels).
#              On Colab, use a Google Drive folder, e.g. /content/drive/MyDrive/wheels,
#              so the wheel survives runtime resets.
#
# Wheels are stored in a subfolder named after the Python version, torch version and GPU
# architectures, e.g. WHEEL_DIR/cp313-torch2.14.1_cu130-sm75. If a matching wheel already exists,
# it is installed instead of rebuilding.
#
# Environment variables (all optional):
#   TCNN_DIR                 tiny-cuda-nn checkout to build from. Cloned there if missing.
#                            Default: the checkout containing this script, else ./tiny-cuda-nn.
#   TCNN_REPO                Repository to clone (default: https://github.com/nvlabs/tiny-cuda-nn).
#   TCNN_CUDA_ARCHITECTURES  GPU architectures to build for, e.g. "75;80;89". Default: the current GPU.
#   MAX_JOBS                 Parallel compile jobs (default: number of CPUs).
#   PYTHON                   Python interpreter to use (default: python3).
#   FORCE_BUILD=1            Rebuild even if a matching wheel exists.
#   INSTALL=0                Only build the wheel, don't install or test it.

set -euo pipefail

WHEEL_DIR="$(realpath -m "${1:-./wheels}")"
PYTHON="${PYTHON:-python3}"
TCNN_REPO="${TCNN_REPO:-https://github.com/nvlabs/tiny-cuda-nn}"
MAX_JOBS="${MAX_JOBS:-$(nproc)}"
FORCE_BUILD="${FORCE_BUILD:-0}"
INSTALL="${INSTALL:-1}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${TCNN_DIR:-}" ]]; then
	if [[ -f "$script_dir/../bindings/torch/setup.py" ]]; then
		TCNN_DIR="$(realpath "$script_dir/..")"
	else
		TCNN_DIR="$(realpath -m ./tiny-cuda-nn)"
	fi
fi

log() { echo -e "\033[1;34m[tcnn]\033[0m $*"; }
die() { echo -e "\033[1;31m[tcnn] ERROR:\033[0m $*" >&2; exit 1; }

# --- Inspect the environment --------------------------------------------------------------------

read -r py_tag torch_version torch_cuda gpu_cc gpu_name < <("$PYTHON" - <<'EOF'
import sys, torch
if not torch.cuda.is_available() or torch.version.cuda is None:
    print("none none none none none"); sys.exit()
major, minor = torch.cuda.get_device_capability()
name = torch.cuda.get_device_name().replace(" ", "_")
print(f"cp{sys.version_info.major}{sys.version_info.minor} {torch.__version__} {torch.version.cuda} {major}{minor} {name}")
EOF
)

[[ "$torch_cuda" != "none" ]] || die "PyTorch can't see a CUDA GPU. On Colab, switch to a GPU runtime (Runtime -> Change runtime type)."

archs="${TCNN_CUDA_ARCHITECTURES:-$gpu_cc}"
archs_tag="sm$(echo "$archs" | tr ',;' '__' | sed 's/_/_sm/g')"
wheel_key="${py_tag}-torch${torch_version//+/_}-${archs_tag}"
wheel_subdir="$WHEEL_DIR/$wheel_key"

log "Python $py_tag, torch $torch_version (CUDA $torch_cuda), GPU $gpu_name (sm$gpu_cc)"
log "Target architectures: $archs"

# --- Install and test ---------------------------------------------------------------------------

install_and_test() {
	local wheel="$1"
	log "Installing $(basename "$wheel")"
	"$PYTHON" -m pip install --force-reinstall --no-deps "$wheel"

	log "Testing the installed package"
	# Run from / so a tinycudann folder in the current directory can't shadow the installed one.
	(cd / && "$PYTHON" - <<'EOF'
import torch, tinycudann as tcnn
enc = tcnn.Encoding(3, {"otype": "HashGrid", "n_levels": 16, "n_features_per_level": 2,
                        "log2_hashmap_size": 19, "base_resolution": 16, "per_level_scale": 2.0})
x = torch.rand(1024, 3, device="cuda")
y = enc(x)
y.float().sum().backward()
assert y.shape == (1024, 32), y.shape
print(f"tinycudann works: output {tuple(y.shape)}, {enc.params.numel()} params")
EOF
	)
}

existing_wheel="$(ls -t "$wheel_subdir"/tinycudann-*.whl 2>/dev/null | head -n1 || true)"
if [[ -n "$existing_wheel" && "$FORCE_BUILD" != "1" ]]; then
	log "Found a matching wheel: $existing_wheel"
	if [[ "$INSTALL" == "0" ]]; then
		log "INSTALL=0, nothing to do. Set FORCE_BUILD=1 to rebuild."
		exit 0
	fi
	if install_and_test "$existing_wheel"; then
		log "Done (reused existing wheel)."
		exit 0
	fi
	log "The existing wheel didn't work, rebuilding."
fi

# --- Check the CUDA compiler --------------------------------------------------------------------

command -v nvcc >/dev/null || die "nvcc not found. Install a CUDA $torch_cuda toolkit or add it to PATH."
nvcc_version="$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')"
log "nvcc $nvcc_version"
[[ "${nvcc_version%%.*}" == "${torch_cuda%%.*}" ]] || \
	die "nvcc is CUDA $nvcc_version but torch was built with CUDA $torch_cuda. PyTorch refuses to build extensions when the major versions differ. Install a CUDA ${torch_cuda%%.*}.x toolkit."

# --- Get the source -----------------------------------------------------------------------------

if [[ -f "$TCNN_DIR/bindings/torch/setup.py" ]]; then
	log "Using existing checkout at $TCNN_DIR"
	git -C "$TCNN_DIR" submodule update --init --recursive
else
	log "Cloning $TCNN_REPO into $TCNN_DIR"
	git clone --recursive "$TCNN_REPO" "$TCNN_DIR"
fi

# --- Patch setup.py for recent setuptools and PyTorch ---------------------------------------------
# - pkg_resources is no longer shipped with recent setuptools.
# - PyTorch >= 2.10 headers need C++20. Only host C++ sources include them, so only the host
#   compiler is switched; nvcc stays on C++17 because it fails on fmt and libstdc++ in C++20 mode.

"$PYTHON" - "$TCNN_DIR/bindings/torch/setup.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
if "host_cpp_standard" in s:
    print("[tcnn] setup.py already patched")
    sys.exit()
edits = [
    ("from pkg_resources import parse_version", "from packaging.version import parse as parse_version"),
    ('print(f"Targeting C++ standard {cpp_standard}")',
     'host_cpp_standard = max(cpp_standard, 20) if parse_version(torch.__version__.split("+")[0]) >= parse_version("2.10") else cpp_standard\n'
     'print(f"Targeting C++ standard {cpp_standard} (CUDA) and {host_cpp_standard} (host)")'),
    ('-std=c++{cpp_standard}"]', '-std=c++{host_cpp_standard}"]'),
    ('/std:c++{cpp_standard}"]', '/std:c++{host_cpp_standard}"]'),
]
for old, new in edits:
    if s.count(old) != 1:
        sys.exit(f"[tcnn] ERROR: setup.py has changed upstream, can't find: {old}")
    s = s.replace(old, new)
open(p, "w").write(s)
print("[tcnn] Patched setup.py")
EOF

# --- Build --------------------------------------------------------------------------------------

log "Building the wheel with $MAX_JOBS jobs (this takes a while; already compiled files are reused)"
mkdir -p "$wheel_subdir"
rm -f "$wheel_subdir"/tinycudann-*.whl
(
	cd "$TCNN_DIR"
	TCNN_CUDA_ARCHITECTURES="$archs" MAX_JOBS="$MAX_JOBS" \
		"$PYTHON" -m pip wheel --no-build-isolation --no-deps -w "$wheel_subdir" ./bindings/torch
)

wheel="$(ls -t "$wheel_subdir"/tinycudann-*.whl | head -n1)"
log "Saved $wheel"

if [[ "$INSTALL" != "0" ]]; then
	install_and_test "$wheel"
fi
log "Done."
