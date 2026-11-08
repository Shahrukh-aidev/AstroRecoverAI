#!/usr/bin/env bash
cd "/home/shahrukh/Desktop/ML Project/AstroRecoverAI" || exit 1
source .venv/bin/activate
for i in $(seq 1 100); do
  echo "=== attempt $i at $(date) ==="
  python scripts/clean_partial_downloads.py
  timeout 10800 python -u scripts/download_hags_complete.py --download --n-fields 0 && break
  echo "attempt $i ended with an error or timeout, retrying in 120 s"
  sleep 120
done
echo "=== loop finished at $(date) ==="
