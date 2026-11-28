#!/usr/bin/env python3
"""常駐版 Nemotron ASR 服務 (keep the model warm).

載入一次 15GB 模型後常駐記憶體，之後每次轉稿只做 encode+decode，
一支 30 秒的片從 ~13 秒（含載模型）降到 ~3-5 秒。

啟動：  cd ~/nemotron-asr-test && .venv/bin/python asr_server.py
健康檢查： curl 'http://127.0.0.1:8799/health'
轉稿：  curl 'http://127.0.0.1:8799/transcribe?path=/abs/a.wav&lang=zh&vocab=Claude Code,Codex'
        （path 支援 wav/mp3/m4a/mp4，非 wav 會自動用 ffmpeg 轉 16k 單聲道）

只綁 127.0.0.1，純本機，不對外。
"""
import sys
import json
import time
import subprocess
import tempfile
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent / "model"))
import numpy as np
from mlx_audio.stt.utils import load_audio
from mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe import ASR_PROMPT
from nemo_mlx.pipeline import Transcriber

HOST = "127.0.0.1"
PORT = int(os.environ.get("ASR_PORT", "8799"))

# 預設 ASR_PROMPT 對中文口白仍會翻成英文，中文片用這個強制 prompt。
ZH_PROMPT = (
    "請將這段音訊逐字轉錄成繁體中文，保持說話者原本的語言（中文），"
    "絕對不要翻譯成英文。保留技術名詞與品牌名原文。"
)

print("[asr] loading Nemotron model (one-time, ~10s)...", flush=True)
_t0 = time.time()
TR = Transcriber()
print(f"[asr] model ready in {time.time() - _t0:.1f}s — listening on {HOST}:{PORT}", flush=True)


def _to_wav(path: str) -> tuple[str, bool]:
    """Return (wav_path, is_temp). Converts non-wav via ffmpeg to 16k mono."""
    if path.lower().endswith(".wav"):
        return path, False
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1", out],
        check=True, capture_output=True,
    )
    return out, True


def transcribe(audiofile: str, vocab: str = "", lang: str = "auto") -> str:
    base = ZH_PROMPT if lang == "zh" else ASR_PROMPT
    prompt = base + (f"\nContextual vocabulary: {vocab}" if vocab else "")
    wav, is_temp = _to_wav(audiofile)
    try:
        audio = np.array(load_audio(wav))
    finally:
        if is_temp:
            try:
                os.remove(wav)
            except OSError:
                pass
    emb = TR.encode(audio)
    tokens, e = TR.build_inputs(TR.prompt_ids(prompt=prompt), emb)
    if TR.spec is not None:
        cache, first, drafts = TR.spec.prefill(tokens, e)
        out = TR.spec.decode(cache, first, drafts, 512)
    else:
        cache, first = TR.prefill(tokens, e)
        out = TR.decode(cache, first, 512)
    return TR.tok.decode(out, skip_special_tokens=True).strip()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            return self._send(200, {"status": "ready"})
        if parsed.path != "/transcribe":
            return self._send(404, {"error": "use /transcribe or /health"})
        q = parse_qs(parsed.query)
        path = (q.get("path") or [""])[0]
        if not path or not Path(path).exists():
            return self._send(400, {"error": "missing or nonexistent 'path'"})
        vocab = (q.get("vocab") or [""])[0]
        lang = (q.get("lang") or ["auto"])[0]
        t0 = time.time()
        try:
            text = transcribe(path, vocab, lang)
        except Exception as exc:  # noqa: BLE001
            return self._send(500, {"error": str(exc)})
        return self._send(200, {"text": text, "elapsed": round(time.time() - t0, 2)})

    def log_message(self, *args):  # silence default logging
        pass


if __name__ == "__main__":
    HTTPServer((HOST, PORT), Handler).serve_forever()
