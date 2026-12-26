#!/bin/bash
set -euo pipefail
b=$1
[[ $b == 144 || $b == 160 ]] || exit 2
python3 - "$2" <<'PY'
import sys, onnx
from onnx import numpy_helper
from pathlib import Path
plan, = onnx.load(sys.argv[1]).graph.initializer
assert plan.name == "plan" and numpy_helper.to_array(plan).nbytes == 17415360
Path("plan.bin").write_bytes(numpy_helper.to_array(plan).tobytes())
PY
python3 stream33.py
g++ -O3 -DBATCH_SIZE=$b -I"$ASCEND_HOME_PATH/include" -c direct.cpp -o direct.o
bisheng -x asc --npu-soc=Ascend310P3 -O3 --cce-auto-sync=off -fPIC -Ikernel stream33.asc -x none direct.o -o direct -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ -lm
./direct "${@:3}"
