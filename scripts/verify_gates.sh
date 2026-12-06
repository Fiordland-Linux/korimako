#!/usr/bin/env bash
set -euo pipefail
fx="target/fixtures"
bash scripts/gen_fixtures.sh "$fx"
cargo run -q -p automix-tools -- verify-gates "$fx/track_124bpm.wav" "$fx/track_122bpm.wav"
cargo run -q -p automix-tools -- render "$fx/track_124bpm.wav" "$fx/track_122bpm.wav" "$fx/blended.wav"
ls -lh "$fx/blended.wav"
