#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Starting LifePulse-AI: Multi-Agent Clinical Triage & Emergency Response System..."
if command -v python3 >/dev/null 2>&1; then
  exec python3 ai_server.py --open
elif command -v python >/dev/null 2>&1; then
  exec python ai_server.py --open
else
  echo "[ERROR] Python 3 not found. Please install Python 3 from https://www.python.org/downloads/"
  exit 1
fi
