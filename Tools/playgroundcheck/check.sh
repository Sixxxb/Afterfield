#!/usr/bin/env bash
# Uses the actual Apple GPU, Xcode's Metal compiler and the production Swift physics.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
app="$here/../../SplatSLAM"
work="$(mktemp -d "${TMPDIR:-/tmp}/playgroundcheck.XXXXXX")"
trap 'rm -rf "$work"' EXIT
xcrun -sdk macosx metal -std=metal3.0 -c "$app/Shaders/Playground.metal" -o "$work/play.air"
xcrun -sdk macosx metallib "$work/play.air" -o "$work/play.metallib"
xcrun swiftc -O -import-objc-header "$app/SplatSLAM-Bridging-Header.h" "$app"/Engine/{PlaygroundCarController,PlaygroundCarMesh,PlaygroundDriveGPU,PlaygroundGPU}.swift \
  "$here"/{depth,drive,carRender,main}.swift -o "$work/check"
"$work/check" "$work/play.metallib"
