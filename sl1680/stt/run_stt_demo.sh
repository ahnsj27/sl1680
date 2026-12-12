#!/usr/bin/env bash
set -euo pipefail

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/debian/.Xauthority}"

cd /home/debian/nfs/stt || exit 1
exec python3 -u /home/debian/nfs/stt/stt_npu_demo.py --lang ko --threshold 220 "$@"
