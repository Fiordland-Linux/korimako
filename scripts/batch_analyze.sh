#!/usr/bin/env bash
set -euo pipefail
dir="${1:-.}"
cache="${2:-target/automix-cache}"
mkdir -p "$cache"
for f in "$dir"/*.{mp3,flac,wav,ogg,opus,m4a}; do
  [ -e "$f" ] || continue
  cargo run -q -p automix-tools -- analyze "$f" "$cache" > /dev/null
  echo "analyzed $f"
done
