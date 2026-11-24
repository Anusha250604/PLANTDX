#!/usr/bin/env bash
set -e

echo "========================================================"
echo "Starting Plant Disease AI System (Development Mode)"
echo "========================================================"

# Trap to kill background jobs on CTRL+C
trap 'kill 0' EXIT

# Start Backend
(cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload) &

# Start Frontend
(cd frontend && npm run dev) &

wait
