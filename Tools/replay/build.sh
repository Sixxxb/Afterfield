#!/bin/bash
# Builds Tools/replay/.build/replay (macOS CLI) from the app's own Engine sources and Metal shaders.
set -e
cd "$(dirname "$0")"
APP=../../SplatSLAM
mkdir -p .build
rm -f ./.build/*.air
for f in $APP/Shaders/*.metal; do
  n=$(basename "$f" .metal)
  xcrun -sdk macosx metal -O2 -I $APP/Shaders -c "$f" -o ./.build/$n.air
done
xcrun -sdk macosx metallib ./.build/*.air -o ./.build/replay.metallib
xcrun -sdk macosx swiftc -O -import-objc-header $APP/Shaders/ShaderTypes.h \
  $APP/Engine/MapTrainer.swift $APP/Engine/Settings.swift $APP/Engine/GaussianMap.swift \
  $APP/Engine/TrainingRasterizer.swift $APP/Engine/MetalContext.swift $APP/Engine/GPUPrimitives.swift \
  $APP/Engine/TSDFVolume.swift $APP/Engine/MathUtils.swift $APP/Engine/DatasetRecorder.swift \
  $APP/Engine/LiveTrainingBudget.swift $APP/Engine/CaptureExposure.swift $APP/Engine/LoopClosure.swift main.swift -o ./.build/replay
echo "built .build/replay; run with AFTERFIELD_METALLIB=$(pwd)/.build/replay.metallib"
