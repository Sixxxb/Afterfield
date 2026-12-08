#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="$(mktemp -d "${TMPDIR:-/tmp}/pacingcheck.XXXXXX")"
trap 'rm -rf "$build"' EXIT
swiftc -O "$here/../../SplatSLAM/Engine/LiveTrainingBudget.swift" "$here/main.swift" -o "$build/check"
"$build/check"
