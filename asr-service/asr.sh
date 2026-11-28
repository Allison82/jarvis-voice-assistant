#!/bin/bash
# 常駐 Nemotron ASR 的客戶端：把音訊/影片丟給常駐服務，秒出逐字稿。
# 用法：./asr.sh <audio|video> [lang: zh|auto] [vocab,逗號分隔]
#   ./asr.sh a.wav
#   ./asr.sh reel.mp4 zh "Claude Code,Codex,Gemini CLI"
# 服務沒開會自動幫你開（首次載模型約 10 秒，之後每支約 1-5 秒）。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${ASR_PORT:-8799}"

AUDIO="${1:?用法: asr.sh <audio|video> [lang=zh|auto] [vocab]}"
LANG_="${2:-auto}"
VOCAB="${3:-}"
[ -f "$AUDIO" ] || { echo "找不到檔案: $AUDIO" >&2; exit 1; }
ABS="$(cd "$(dirname "$AUDIO")" && pwd)/$(basename "$AUDIO")"

if ! curl -s --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  "$DIR/start_asr_server.sh" >&2
fi

curl -s --max-time 180 --get "http://127.0.0.1:${PORT}/transcribe" \
  --data-urlencode "path=${ABS}" \
  --data-urlencode "lang=${LANG_}" \
  --data-urlencode "vocab=${VOCAB}"
echo
