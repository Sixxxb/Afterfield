#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dir="${TMPDIR:-/tmp}/pacingcheck-adaptive"
mkdir -p "$dir"
cp "$here/adaptive_main.swift" "$dir/main.swift"      # top-level code must live in main.swift
swiftc -O "$here/../../SplatSLAM/Engine/LiveTrainingBudget.swift" "$dir/main.swift" -o "$dir/check"
"$dir/check"
