#!/bin/bash
# 啟動常駐 Nemotron ASR 服務（已在跑就不重複啟動）。
# 用法：./start_asr_server.sh
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${ASR_PORT:-8799}"

if curl -s --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "ASR 服務已在 http://127.0.0.1:${PORT} 運行"
  exit 0
fi

cd "$DIR"
nohup .venv/bin/python asr_server.py > /tmp/asr_server.log 2>&1 &
echo "已啟動 ASR 服務 (pid $!)，載入模型中…（首次約 10 秒）。log: /tmp/asr_server.log"

for _ in $(seq 1 40); do
  if curl -s --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "就緒 ✅ http://127.0.0.1:${PORT}"
    exit 0
  fi
  sleep 0.5
done
echo "等待就緒逾時，請看 /tmp/asr_server.log" >&2
exit 1
