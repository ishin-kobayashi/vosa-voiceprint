#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
out=${1:-build}
if [[ -e "$out" ]]; then echo "Choose a new build directory: $out" >&2; exit 1; fi
msopgen gen -i op.json -c ai_core-Ascend310P3 -f onnx -lan cpp -out "$out"
cp kernel/* "$out/op_kernel/"
cp host.cpp "$out/op_host/vosa_stable.cpp"
cd "$out"
sed -i 's/"customize"/"vosastable"/' CMakePresets.json
plugin=framework/onnx_plugin/vosa_stable_plugin.cc
sed -i 's/OriginOpType("")/OriginOpType("vosa::1::VosaStable")/; /To do:/d' "$plugin"
grep -q 'OriginOpType("vosa::1::VosaStable")' "$plugin"
grep -q '"vosastable"' CMakePresets.json
sed -i '1i npu_op_kernel_options(ascendc_kernels ALL OPTIONS --cce-auto-sync=off)' op_kernel/CMakeLists.txt
sed -i 's/-j$(nproc)/-j1/' build.sh
bash build.sh
test -s build_out/custom_opp_*.run
