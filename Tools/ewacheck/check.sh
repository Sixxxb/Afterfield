#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
shaders="$here/../../SplatSLAM/Shaders"
build="$(mktemp -d "${TMPDIR:-/tmp}/ewacheck.XXXXXX")"
trap 'rm -rf "$build"' EXIT
for file in Display LegacyLive; do
  xcrun -sdk macosx metal -std=metal3.0 -c "$shaders/$file.metal" -o "$build/$file.air"
done
xcrun -sdk macosx metallib "$build/Display.air" "$build/LegacyLive.air" -o "$build/test.metallib"
xcrun -sdk macosx clang++ -std=c++17 -fobjc-arc -O2 -I "$shaders" -framework Metal -framework Foundation "$here/main.mm" -o "$build/test"
"$build/test" "$build/test.metallib"
