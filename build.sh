#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Load CANN first}"
bisheng -x asc --npu-soc=Ascend310P3 "${OPT:--O3}" --cce-auto-sync=off -fPIC -shared mega.asc -o mega.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -O3 -std=c++17 -I"$ASCEND_HOME_PATH/include" membench.cpp -o membench -L"$ASCEND_HOME_PATH/lib64" -lascendcl -ldl
