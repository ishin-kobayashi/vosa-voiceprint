#!/bin/bash
set -e
g++ -O3 -std=c++17 -I"$ASCEND_HOME_PATH/include" replay.cpp -o replay -L"$ASCEND_HOME_PATH/lib64" -lascendcl -ldl
