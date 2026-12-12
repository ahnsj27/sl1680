#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_USER="${REMOTE_USER:-debian}"
REMOTE_HOST="${REMOTE_HOST:-192.168.123.130}"
REMOTE_DIR="${REMOTE_DIR:-/mnt/storage/storage/enc_media}"
LOCAL_DIR="${1:-${SCRIPT_DIR}/enc_media}"

mkdir -p "${LOCAL_DIR}"

echo "[COPY] ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR} -> ${LOCAL_DIR}/"
ssh -o StrictHostKeyChecking=accept-new "${REMOTE_USER}@${REMOTE_HOST}" \
  "tar --warning=no-file-changed -C '${REMOTE_DIR}' -cf - . || [ \$? -eq 1 ]" | tar -C "${LOCAL_DIR}" -xvf -

echo "[DONE] 복사 완료: ${LOCAL_DIR}"
