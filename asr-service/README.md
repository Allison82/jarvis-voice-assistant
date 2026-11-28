# 常駐 ASR 服務（Warm Nemotron over localhost）

把 NVIDIA Nemotron 3.5 Transcribe 模型**載入一次後常駐記憶體**，透過 localhost HTTP 提供轉稿。
給「不是一直開著的麥克風」那種零散需求用——例如把一支下載下來的短影片轉逐字稿。

## 為什麼要這個

jarvis 本體（一直聽的語音助理）早就把模型常駐著，所以耳朵只花 ~1 秒。
但如果是**另外**要轉一支影片／音檔，每次都重新 `python transcribe.py` 會把 15GB 模型重載一次 → 一支 30 秒的片要 ~13 秒，其中大半都在載模型。

這支服務讓模型常駐、對外只開一個 localhost 埠，之後每支只做 encode+decode：

| | 冷啟動（每次重載模型） | 常駐服務（warm） |
|---|---|---|
| 30 秒短片 | ~13 秒 | **~1–5 秒** |

## 用法

```bash
# 啟動（已在跑就不重複開；首次載模型約 10 秒）
./start_asr_server.sh

# 轉稿：asr.sh <audio|video> [lang: zh|auto] [vocab,逗號分隔]
./asr.sh reel.mp4 zh "Claude Code,Codex,Gemini CLI"
# → {"text": "...", "elapsed": 1.15}
```

`asr.sh` 會在服務沒開時自動幫你開。非 wav 檔會自動用 ffmpeg 轉 16k 單聲道。

## 直接打 API

```bash
curl 'http://127.0.0.1:8799/health'
curl --get 'http://127.0.0.1:8799/transcribe' \
  --data-urlencode 'path=/abs/path/a.wav' \
  --data-urlencode 'lang=zh' \
  --data-urlencode 'vocab=Claude Code,NVIDIA'
```

- `lang=zh`：強制逐字輸出中文。**必要**——預設 prompt 雖寫「do not translate」，對中文口白仍會翻成英文，所以中文片一定要帶 `lang=zh`。
- `vocab`：逗號分隔的字庫（hotwords），餵影片裡會出現的品牌／技術詞，Nemotron 就不會聽錯（例如沒帶字庫會把 Claude Code 聽成「CloudCore」，帶了就正確）。

## 說明

- 只綁 `127.0.0.1`，純本機、不對外。
- 單執行緒（一次轉一支），對個人用途足夠；mlx 推論不必擔心並發。
- 假設跟 jarvis 共用 `~/nemotron-asr-test/` 的 `.venv` 與模型。
- 要開機自動啟動可自己包一個 launchd（可參考 `../launchd/`）；常駐會固定吃 ~16GB RAM，不需要時關掉即可。
