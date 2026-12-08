#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
shaders="$here/../../SplatSLAM/Shaders"
work="$(mktemp -d "${TMPDIR:-/tmp}/afterfield-spatial-fx.XXXXXX")"
trap 'rm -rf "$work"' EXIT
for shader in Display LegacyLive SpatialFX; do
    xcrun -sdk macosx metal -std=metal3.0 -I "$shaders" -c "$shaders/$shader.metal" -o "$work/$shader.air"
done
xcrun -sdk macosx metallib "$work/Display.air" "$work/LegacyLive.air" "$work/SpatialFX.air" -o "$work/fx.metallib"
xcrun -sdk macosx clang++ -std=c++17 -O2 -fobjc-arc -I "$shaders" -framework Metal -framework Foundation "$here/main.mm" -o "$work/check"
"$work/check" "$work/fx.metallib"
