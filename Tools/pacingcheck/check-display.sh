#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/display-pacing.XXXXXX")"
trap 'rm -rf "$work"' EXIT
# Exercise shipping mode selection and the actual presentation timestamp accounting.
{
    echo 'import Foundation'
    echo 'import QuartzCore'
    sed -n '/^final class PresentationCadence {/,/^}/p' "$here/../../SplatSLAM/Engine/LiveScanMetrics.swift"
    sed -n '/^enum DisplayMode:/,/^}/p' "$here/../../SplatSLAM/Engine/DisplayRenderer.swift"
    cat "$here/../../SplatSLAM/Engine/LiveRenderBudget.swift" "$here/display.swift"
} > "$work/main.swift"
swiftc -O "$work/main.swift" -o "$work/check"
"$work/check"
