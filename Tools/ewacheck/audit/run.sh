#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash Tools/ewacheck/audit/run.sh path-to-v7-project output-directory" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
shaders="$here/../../../SplatSLAM/Shaders"
v7="$1/SplatSLAM/Shaders"
output="$2"
mkdir -p "$output"
stage="$(mktemp -d "${TMPDIR:-/tmp}/afterfield-render-sweep.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
cp "$shaders/Display.metal" "$stage/Before.metal"
patch -s "$stage/Before.metal" "$here/interpolated.patch"
for variant in before fixed reference legacy; do
    case "$variant" in
        before) source="$stage/Before.metal"; includes="$shaders" ;;
        fixed) source="$shaders/Display.metal"; includes="$shaders" ;;
        reference) source="$v7/Display.metal"; includes="$v7" ;;
        legacy) source="$shaders/LegacyLive.metal"; includes="$shaders" ;;
    esac
    xcrun -sdk macosx metal -std=metal3.0 -I "$includes" -c "$source" -o "$stage/$variant.air"
done
xcrun -sdk macosx metallib "$stage/reference.air" -o "$stage/reference.metallib"
xcrun -sdk macosx clang++ -std=c++17 -O2 -fobjc-arc -I "$shaders" -framework Metal -framework Foundation \
    "$here/sweep.mm" -o "$stage/sweep"
for variant in before fixed; do
    xcrun -sdk macosx metallib "$stage/$variant.air" "$stage/legacy.air" -o "$stage/$variant.metallib"
    "$stage/sweep" "$stage/$variant.metallib" "$stage/reference.metallib" "$output" "$variant" > "$stage/$variant.csv"
done
cat "$stage/before.csv" > "$output/results.csv"
tail -n +2 "$stage/fixed.csv" >> "$output/results.csv"
echo "Wrote per-fixture metrics and 640x480 RGBA probe frames to $output"
