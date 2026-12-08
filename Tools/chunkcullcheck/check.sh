#!/usr/bin/env bash
# Host check of the display chunk frustum culling: conservative (no visible splat dropped) and
# how much of the map the culled preprocess still touches, in append order and in Morton order.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
c++ -O2 -std=c++17 "$here/chunkcull.cpp" -o /tmp/sp_chunkcull
/tmp/sp_chunkcull
/tmp/sp_chunkcull --morton
