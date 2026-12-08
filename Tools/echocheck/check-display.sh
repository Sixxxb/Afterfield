#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sources="$here/../../SplatSLAM"
work="$(mktemp -d "${TMPDIR:-/tmp}/echo-display.XXXXXX")"
trap 'rm -rf "$work"' EXIT
for name in Display LegacyLive; do
    xcrun -sdk macosx metal -std=metal3.0 -O3 -I "$sources/Shaders" \
        -c "$sources/Shaders/$name.metal" -o "$work/$name.air"
done
xcrun -sdk macosx metallib "$work/Display.air" "$work/LegacyLive.air" -o "$work/display.metallib"
xcrun -sdk macosx swiftc -O -import-objc-header "$sources/SplatSLAM-Bridging-Header.h" \
    "$here/display.swift" -o "$work/check"
"$work/check" "$work/display.metallib"
