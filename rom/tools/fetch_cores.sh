#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")/cores" && pwd)"
mkdir -p "$DIR"
for core in bsnes_libretro snes9x_libretro; do
  if [ ! -f "$DIR/${core}.dylib" ]; then
    echo "Downloading ${core}.dylib..."
    curl -sL "https://buildbot.libretro.com/nightly/apple/osx/arm64/latest/${core}.dylib.zip" -o "/tmp/${core}.dylib.zip"
    unzip -o "/tmp/${core}.dylib.zip" -d "$DIR"
    rm -f "/tmp/${core}.dylib.zip"
  fi
done
ls -lh "$DIR"
