#!/bin/bash
# 賈維斯的「眼睛」：NVIDIA Nemotron 3.5 Parse (MLX 8-bit) 文件解析。
# 把一張文件圖片/截圖 → 結構化內容（表格、閱讀順序、版面、多語言 OCR）。純本機、不上雲。
# 用法：./parse.sh <image.png|jpg> [--raw] [max_tokens]
#   ./parse.sh invoice.png              # 預設：清成好讀的 Markdown（表格轉 Markdown 表）
#   ./parse.sh invoice.png --raw        # 原始輸出（含 <x_..><y_..> 座標與 <class_..> 版面標記、LaTeX 表格）
#   ./parse.sh report.jpg --raw 4096
# 一次吃一頁（一張圖）。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$DIR/.venv/bin/python"
MODEL="geoHeil/Nemotron-3.5-Parse-MLX-8bit"
# 文件解析的固定六個控制 token（照模型卡原樣，不可更動）
PROMPT='</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>'

IMG="${1:?用法: parse.sh <image> [--raw] [max_tokens]}"; shift || true
RAW=0
MAXTOK=8744
for a in "$@"; do
  case "$a" in
    --raw) RAW=1 ;;
    ''|*[!0-9]*) ;;         # 忽略非數字
    *) MAXTOK="$a" ;;
  esac
done
[ -f "$IMG" ] || { echo "找不到檔案: $IMG" >&2; exit 1; }
ABS="$(cd "$(dirname "$IMG")" && pwd)/$(basename "$IMG")"

run() {
  "$PY" -m mlx_vlm.generate \
    --model "$MODEL" \
    --image "$ABS" \
    --prompt "$PROMPT" \
    --temperature 0 \
    --max-tokens "$MAXTOK" \
    --repetition-penalty 1.1 \
    --repetition-context-size 0
}

if [ "$RAW" -eq 1 ]; then
  run
else
  run | "$PY" "$DIR/clean_parse.py"
fi
