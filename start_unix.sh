#!/usr/bin/env bash
set -e
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========================================================"
echo "  NeRStudio - 3D Scene Reconstruction & Editing System"
echo "========================================================"
echo

echo "[1/3] Starting Python Backend (port 8765)..."
cd "$BASE_DIR"
python main.py --host 0.0.0.0 --port 8765 &
BACKEND_PID=$!
echo "  Backend PID: $BACKEND_PID"

sleep 3

echo
echo "[2/3] Installing Frontend Dependencies (if needed)..."
cd "$BASE_DIR/frontend"
if [ ! -d "node_modules" ]; then
  npm install
fi

echo
echo "[3/3] Starting Frontend Dev Server (port 5173)..."
npm run dev &
FRONTEND_PID=$!
echo "  Frontend PID: $FRONTEND_PID"

echo
echo "========================================================"
echo "  Services started:"
echo "  Backend API:  http://127.0.0.1:8765"
echo "  Frontend UI:  http://127.0.0.1:5173"
echo "========================================================"
echo

trap "echo 'Stopping services...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" SIGINT SIGTERM
wait
