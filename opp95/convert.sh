#!/bin/bash
set -eo pipefail
base=${1%.onnx}
export TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
b=$(python3 -c 'import onnx,sys; print(onnx.load(sys.argv[1]).graph.input[0].type.tensor_type.shape.dim[0].dim_value)' "$base.onnx")
cfg=$(mktemp --suffix=.ini)
trap 'rm -f "$cfg"' EXIT
cat >"$cfg" <<EOF
[om_converter]
input_name_vector=frames:history
input_shape_vector=$b,4352:$b,799776
input_data_type_vector=FLOAT32:FLOAT32
output_name_vector=audio:updated
output_shape_vector=$b,1024:$b,799776
output_data_type_vector=FLOAT32:FLOAT32
EOF
atc --framework=5 --model="$base.onnx" --output="$base" --soc_version=Ascend310P3 --precision_mode=must_keep_origin_dtype
converter_lite --configFile="$cfg" --fmk=OM --device=Ascend --modelFile="$base.om" --outputFile="$base" --saveType=MINDIR
test -s "$base.mindir"
