#!/usr/bin/env bash
# Scheduled sentiment job: process all ticket_sentiments rows with NULL sentiment_polarity.
# Install via scripts/crontab.example (every 4 hours, server local time).
set -euo pipefail

log_ts() { date "+%Y-%m-%d %H:%M:%S %z"; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOCK_DIR="${ROOT}/logs/.sentiment_pipeline.lockdir"
mkdir -p "${ROOT}/logs"

if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "$(log_ts) | SKIP | Another sentiment pipeline run is already active"
  exit 0
fi
trap 'rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT

LOG_FILE="${ROOT}/logs/cron_sentiment_pipeline.log"
PYTHON="${ROOT}/venv/bin/python"

if [[ ! -x "${PYTHON}" ]]; then
  echo "$(log_ts) | ERROR | Missing venv: ${PYTHON}" >> "${LOG_FILE}"
  exit 1
fi

if [[ ! -f "${ROOT}/.env" ]]; then
  echo "$(log_ts) | ERROR | Missing .env in ${ROOT}" >> "${LOG_FILE}"
  exit 1
fi

{
  echo "======== $(log_ts) | START | cwd=${ROOT} ========"
  "${PYTHON}" main.py --all
  echo "======== $(log_ts) | END ========"
} >> "${LOG_FILE}" 2>&1
