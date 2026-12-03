#!/usr/bin/env bash
# Start DeepShield Edge. Usage: ./run.sh
cd "$(dirname "$0")"
[ -f .env ] && set -a && . ./.env && set +a
[ -d .venv ] && . .venv/bin/activate
exec python3 -m uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --log-level warning
