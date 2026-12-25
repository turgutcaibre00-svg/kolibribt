#!/usr/bin/env bash
# Build the native KolibriBT core and place the shared library inside the package.
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release
cargo build --release --bin kolibri_rs
mkdir -p ../kolibribt/_native
case "$(uname -s)" in
  Darwin) cp target/release/libkolibribt_core.dylib ../kolibribt/_native/ ;;
  MINGW*|MSYS*|CYGWIN*) cp target/release/kolibribt_core.dll ../kolibribt/_native/ ;;
  *) cp target/release/libkolibribt_core.so ../kolibribt/_native/ ;;
esac
echo "built lib: $(ls -lh ../kolibribt/_native/ | tail -1)"
echo "built cli: $(ls -lh target/release/kolibri_rs | tail -1)"
