#!/usr/bin/env bash
# Syntax/type-checks every .metal file with clang against the stand-in <metal_stdlib>.
# Catches typos, wrong arity/types, undeclared identifiers. Address-space rules and
# Metal-specific semantics are not modelled (reviewed by hand; Xcode is authoritative).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SHADERS="$HERE/../../SplatSLAM/Shaders"
status=0
for f in "$SHADERS"/*.metal; do
  if clang++ -std=c++17 -fsyntax-only -x c++ -Wall -Wextra -Wno-unknown-attributes \
       -Wno-unused-parameter -Wno-unused-function -Wno-missing-braces \
       -I "$HERE/include" -I "$SHADERS" "$f"; then
    echo "ok    $(basename "$f")"
  else
    echo "FAIL  $(basename "$f")"; status=1
  fi
done
exit $status
