#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
shaders="$root/SplatSLAM/Shaders"
work="$(mktemp -d "${TMPDIR:-/tmp}/afterfield-edit.XXXXXX")"
trap 'rm -rf "$work"' EXIT
for shader in Display LegacyLive SpatialEdit; do
    xcrun -sdk macosx metal -std=metal3.0 -I "$shaders" -c "$shaders/$shader.metal" -o "$work/$shader.air"
done
xcrun -sdk macosx metallib "$work/Display.air" "$work/LegacyLive.air" "$work/SpatialEdit.air" -o "$work/edit.metallib"
xcrun -sdk macosx clang++ -std=c++17 -O2 -fobjc-arc -I "$shaders" -framework Metal -framework Foundation "$here/main.mm" -o "$work/check"
"$work/check" "$work/edit.metallib"
