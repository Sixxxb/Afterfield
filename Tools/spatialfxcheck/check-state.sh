#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
app="$here/../../SplatSLAM"
work="$(mktemp -d "${TMPDIR:-/tmp}/spatial-state.XXXXXX")"
trap 'rm -rf "$work"' EXIT
xcrun swiftc -O -import-objc-header "$app/SplatSLAM-Bridging-Header.h" \
    "$app/Engine/SpatialFX.swift" "$app/Engine/AudioShockwaveController.swift" \
    "$here/state.swift" -o "$work/check"
"$work/check"
