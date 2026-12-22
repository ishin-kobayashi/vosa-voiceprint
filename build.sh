#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
out=${1:-build}
if [[ -e "$out" ]]; then echo "Choose a new build directory: $out" >&2; exit 1; fi
msopgen gen -i op.json -c ai_core-Ascend310P3 -f onnx -lan cpp -out "$out"
cp kernel/* "$out/op_kernel/"
cp host.cpp "$out/op_host/vosa_native.cpp"
cd "$out"
sed -i 's/"customize"/"vosanative"/' CMakePresets.json
plugin=framework/onnx_plugin/vosa_native_plugin.cc
sed -i 's/OriginOpType("")/OriginOpType("vosa::1::VosaNative")/; /To do:/d' "$plugin"
grep -q 'OriginOpType("vosa::1::VosaNative")' "$plugin"
grep -q '"vosanative"' CMakePresets.json
sed -i '1i npu_op_kernel_options(ascendc_kernels ALL OPTIONS --cce-auto-sync=off)' op_kernel/CMakeLists.txt
sed -i 's/-j$(nproc)/-j1/' build.sh
bash build.sh
test -s build_out/custom_opp_*.run
