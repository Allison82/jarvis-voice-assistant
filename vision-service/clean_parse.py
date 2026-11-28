#!/usr/bin/env python3
"""把 Nemotron Parse 的原始輸出（含 <x_..><y_..><class_..> 座標標記與 LaTeX 表格）
清成人類好讀的 Markdown：拿掉座標/類別 token，LaTeX tabular 轉成 Markdown 表格。
用法：parse.sh 產生原始輸出 → 這支 stdin 進、乾淨 Markdown 出。
  cat raw.txt | python clean_parse.py
"""
import sys, re


def latex_table_to_md(body: str) -> str:
    rows = [r.strip() for r in body.split(r"\\") if r.strip()]
    md_rows = []
    for r in rows:
        cells = [c.strip() for c in r.split("&")]
        out = []
        for c in cells:
            c = re.sub(r"\\thead\{([^}]*)\}", r"\1", c)
            c = c.replace(r"\mbox{}", "").replace(r"\$", "$")
            c = re.sub(r"\*\*([^*]*)\*\*", r"\1", c)  # drop bold markers inside cells
            out.append(c.strip())
        md_rows.append(out)
    if not md_rows:
        return ""
    ncol = max(len(r) for r in md_rows)
    md_rows = [r + [""] * (ncol - len(r)) for r in md_rows]
    lines = ["| " + " | ".join(md_rows[0]) + " |",
             "| " + " | ".join(["---"] * ncol) + " |"]
    for r in md_rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def clean(text: str) -> str:
    # LaTeX tables → Markdown
    def repl(m):
        return "\n" + latex_table_to_md(m.group(1)) + "\n"
    text = re.sub(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", repl, text, flags=re.S)
    # strip coordinate + class tokens
    text = re.sub(r"<x_[0-9.]+>", "", text)
    text = re.sub(r"<y_[0-9.]+>", "", text)
    text = re.sub(r"<class_[A-Za-z_-]+>", "", text)
    # tidy whitespace
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


if __name__ == "__main__":
    sys.stdout.write(clean(sys.stdin.read()))
