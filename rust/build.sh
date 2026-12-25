#!/usr/bin/env bash
# Build the native KolibriBT core and place the shared library inside the package.
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release
mkdir -p ../kolibribt/_native
case "$(uname -s)" in
  Darwin) cp target/release/libkolibribt_core.dylib ../kolibribt/_native/ ;;
  MINGW*|MSYS*|CYGWIN*) cp target/release/kolibribt_core.dll ../kolibribt/_native/ ;;
  *) cp target/release/libkolibribt_core.so ../kolibribt/_native/ ;;
esac
echo "built: $(ls -lh ../kolibribt/_native/ | tail -1)"
