#!/usr/bin/env bash
# Runs all host-side checks (Linux or macOS with clang/g++).
set -e
cd "$(dirname "$0")"
echo "== gradient check =="; c++ -O2 -std=c++17 gradcheck/gradcheck.cpp -o /tmp/sp_gradcheck && /tmp/sp_gradcheck
echo "== scan / radix sort emulation =="; c++ -O2 -std=c++17 sortcheck/sortcheck.cpp -o /tmp/sp_sortcheck && /tmp/sp_sortcheck
echo "== display chunk culling =="; ./chunkcullcheck/check.sh
echo "== Metal syntax check =="; ./metalcheck/check.sh
echo "== simulator build =="; c++ -O2 -std=c++17 sim/splatsim.cpp -o /tmp/sp_splatsim && echo "ok    splatsim"
