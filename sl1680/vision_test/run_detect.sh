#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
TARGET_SCRIPT="${SCRIPT_DIR}/usb_cam_npu_detect.py"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python3"
fi

exec "${PYTHON_BIN}" "${TARGET_SCRIPT}" "$@"
