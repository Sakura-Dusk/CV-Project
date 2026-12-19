#!/usr/bin/env bash
# Build a separate BIT* executable. Keep the original vendor/plan intact.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mkdir -p build/include
tar -xzf headers.tar.gz -C build/include
"${CXX:-g++}" -std=c++17 -O2 -static -Iinclude -Ibuild/include bitstar.cpp -o build/plan.new
mv -- build/plan.new build/plan
printf 'Built %s/build/plan\n' "$PWD"
