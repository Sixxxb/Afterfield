#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/capture-exposure.XXXXXX")"
trap 'rm -rf "$work"' EXIT
swiftc -O "$here/../../SplatSLAM/Engine/CaptureExposure.swift" "$here/main.swift" -o "$work/check"
"$work/check"
