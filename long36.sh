#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python stream33.py
g++ -O3 -I"$ASCEND_HOME_PATH/include" -c long36.cpp -o long36.o
bisheng -x asc --npu-soc=Ascend310P3 -O3 --cce-auto-sync=off -fPIC -Ikernel stream33.asc -x none long36.o -o long36 -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ -lm
for d in precise/real128 tune/hold128;do
 ./long36 "../../$d" ../../tune/real95/w.bin "$@" | tee "long36_${d##*/}.log"
done
