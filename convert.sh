#!/bin/bash
set -eo pipefail
: "${LITE:?Set LITE to the extracted Lite SDK directory}"
C=$(realpath "$LITE/tools/converter")
R=$(realpath "$LITE/runtime")
src=$(dirname "$(realpath "$0")")
model=$(realpath "$1")
base=${model%.onnx}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export LD_LIBRARY_PATH="$C/lib:$R/lib:${LD_LIBRARY_PATH:-}"
export TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
g++ -Wl,-z,nodelete -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -fPIC -shared "$src/parser.cpp" \
    -I"$C" -I"$C/include" -I"$C/include/third_party" -I"$R" -I"$R/include" \
    -L"$C/lib" -lmindspore_converter -lmindspore_ops_lite -lmindspore_core_lite -o "$tmp/parser.so"
cat > "$tmp/config.ini" <<EOF
[registry]
plugin_path=$tmp/parser.so
[ascend_context]
enable_custom_op=true
EOF
# CANN 9.2.1 can reuse a device binary built with mask optimization disabled.
# Scope the cache and compiler overrides to this converter invocation.
mkdir -p "$tmp/cache"
ASCEND_CACHE_PATH="$tmp/cache" OP_COMPILER_CACHE_MODE=disable \
CCC_OVERRIDE_OPTIONS="${CCC_OVERRIDE_OPTIONS:+$CCC_OVERRIDE_OPTIONS }+-O3 +-mllvm +-cce-aicore-mask-opt=true" \
"$C/converter/converter_lite" --configFile="$tmp/config.ini" --fmk=ONNX --device=Ascend \
    --inputDataFormat=NCHW --modelFile="$model" --outputFile="$base" --saveType=MINDIR
test -s "$base.mindir"
