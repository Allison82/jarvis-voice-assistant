# 文件解析「眼睛」（Nemotron 3.5 Parse on Apple Silicon）

賈維斯的「耳朵」是 ASR（語音→文字），這個是「眼睛」：給它一張**文件圖片／截圖**，
它把上面的內容抓成**結構化文字**——標題、段落、閱讀順序、**表格**，還有多語言 OCR。
純本機、不上雲。

用的是 NVIDIA **Nemotron 3.5 Parse**（只有 ~631M 參數的小模型，ParseBench「<1B」組第一），
跑在一個社群轉出來的 **MLX 8-bit** 版（整包約 1.08GB），所以 M 系列 Mac 直接能跑。

## 它能做到

| 丟進去 | 吐出來 |
|---|---|
| 發票／出貨單截圖 | 品項、數量、金額的 Markdown 表格 |
| PDF 擷圖、報告頁 | 標題 / 段落 / 表格，依閱讀順序 |
| 中英混排的文件 | 多語言 OCR（繁中實測可用） |

預設輸出已清成**好讀的 Markdown**（表格轉成 Markdown 表）；加 `--raw` 可拿到原始輸出，
含每個區塊的 `<x_..><y_..>` 座標與 `<class_Title/Text/Table/...>` 版面標記（要做版面分析時用）。

## 裝起來

跟 jarvis 的 ASR 分開一個 venv，因為這個模型需要一個**特製的 mlx-vlm**（上游 PyPI 版還沒收錄
`nemotron_parse_v3_5` 這個 port），版本會跟 ASR 用的 mlx-audio 撞到：

```bash
python3.12 -m venv .venv
.venv/bin/pip install 'mlx-vlm @ git+https://github.com/geoHeil/mlx-vlm.git@393c69d7ae9db566f5a0385db3e257b68288a6f9'
```

模型第一次用會自動下載（也可先抓）：`geoHeil/Nemotron-3.5-Parse-MLX-8bit`。
`parse.sh` 假設 venv 就在它旁邊（`./.venv/`）。

## 用法

```bash
# 預設：清成好讀的 Markdown
./parse.sh invoice.png

# 原始輸出（含座標與版面類別、LaTeX 表格）
./parse.sh report.jpg --raw

# 限制輸出長度
./parse.sh longpage.png --raw 4096
```

一次吃**一頁**（一張圖）。一頁從冷啟動到出結果約數秒（模型小，不像 ASR 要載 15GB）。

## 固定的提示詞（不要改）

文件解析靠一串**六個控制 token** 的固定 prompt，照模型卡原樣，不可更動：

```
</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>
```

`clean_parse.py` 負責把原始輸出清成 Markdown：拿掉 `<x_..><y_..>` 座標與 `<class_..>` 標記，
把 `\begin{tabular}...\end{tabular}` 轉成 Markdown 表格。

## 已知限制 / 誠實話

- **千分位**：實測偶爾會把 `1,360` 的逗號看成句點變成 `1.360`，金額數字要核對。
- 這是**社群轉的 MLX 版**，不是 NVIDIA 官方發佈；作者實測三頁與官方 BF16 輸出一致，
  但官方效能數字（H100 一秒 10.5 頁）是 NVIDIA GPU 的，不是 Apple Silicon。
- MTP（多 token 預測）加速在這個 MLX 版沒有，用的是一般自回歸解碼。
- 一次只吃一頁；多頁要自己切圖、逐頁跑。

## 跟「耳朵」的關係

- 耳朵：`../asr-service/`（Nemotron 3.5 **Transcribe**，語音→文字）
- 眼睛：這裡（Nemotron 3.5 **Parse**，文件圖→結構化文字）

兩個是同一個 Nemotron 家族、都在本機、都帶 NVIDIA 自家模型。接到賈維斯後，就能做到
「念一段話」＋「看一張文件」兩種輸入。
