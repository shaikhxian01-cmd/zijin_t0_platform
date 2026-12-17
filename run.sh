#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "启动紫金矿业 (601899.SH) T+0 量化后端与实盘终端: http://127.0.0.1:8765"
exec python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
