#!/usr/bin/env bash
set -euo pipefail
out="${1:-target/fixtures}"
mkdir -p "$out"

# 124 bpm pulse + bass tone with 6s outro fade (20s)
ffmpeg -y -v error -f lavfi -i "sine=frequency=55:duration=20" \
  -f lavfi -i "anoisesrc=color=pink:duration=20:amplitude=0.05" \
  -filter_complex "[0:a]volume='if(lt(mod(t,60/124),0.08),1.0,0.2)':eval=frame[b];[b][1:a]amix=inputs=2,afade=t=out:st=14:d=6" \
  -ar 44100 -ac 2 "$out/track_124bpm.wav"

# 122 bpm pulse + bass tone (20s)
ffmpeg -y -v error -f lavfi -i "sine=frequency=65:duration=20" \
  -f lavfi -i "anoisesrc=color=pink:duration=20:amplitude=0.05" \
  -filter_complex "[0:a]volume='if(lt(mod(t,60/122),0.08),1.0,0.2)':eval=frame[b];[b][1:a]amix=inputs=2" \
  -ar 44100 -ac 2 "$out/track_122bpm.wav"

echo "generated fixtures in $out"
