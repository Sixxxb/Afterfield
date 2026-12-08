#!/usr/bin/env bash
# macOS with Xcode and its Metal compiler. Optional argument: a v7 Shaders directory for a paired baseline.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
shaders="$here/../../SplatSLAM/Shaders"
build="$(mktemp -d "${TMPDIR:-/tmp}/texelseedcheck.XXXXXX")"
trap 'rm -rf "$build"' EXIT
xcrun -sdk macosx clang++ -std=c++17 -fobjc-arc -O2 -I "$shaders" -framework Metal -framework Foundation \
  "$here/check.mm" "$here/gaps.mm" "$here/grid.mm" "$here/edges.mm" -o "$build/check"
run() {
  local src="$1" mode="$2"
  shift 2
  xcrun -sdk macosx metal -std=metal3.0 "$@" -c "$src/MapOps.metal" -o "$build/check.air"
  xcrun -sdk macosx metallib "$build/check.air" -o "$build/check.metallib"
  "$build/check" "$build/check.metallib" "$mode"
}
if [[ $# -gt 0 ]]; then run "$1" baseline; fi
run "$shaders" checked
run "$shaders" research -DSP_RESEARCH_LEARNED_DEPTH=1
xcrun swiftc -O "$here/../depth-reference/DepthFusionCalibration.swift" "$here/calibration.swift" -o "$build/calibration"
"$build/calibration"
xcrun swiftc -O "$here/../depth-reference/LearnedEdgeCrops.swift" "$here/crops.swift" -o "$build/crops"
"$build/crops"
