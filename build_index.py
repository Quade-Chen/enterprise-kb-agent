"""
build_index.py —— 给任意 txt / md 建检索索引

用法（在 E:\数据分析与可视化\1 目录下）：
    python build_index.py                      # 默认读 handbook.txt
    python build_index.py 你的文档.txt          # 读指定文件

输出：index.json（列表，每项 {"text": 块内容, "vec": 1024 个数字}）
"""

import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rag_tools import split_text, embed          # noqa: E402

SIZE = 300
OVERLAP = 50


def build(src_path, out_path):
    if not os.path.exists(src_path):
        print(f"找不到文件：{src_path}")
        return 1

    with open(src_path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"读到 {src_path}：{len(text)} 字")

    chunks = split_text(text, size=SIZE, overlap=OVERLAP)
    print(f"切成 {len(chunks)} 块（size={SIZE}, overlap={OVERLAP}）")

    items = []
    for i, c in enumerate(chunks, 1):
        vec = embed(c)
        if isinstance(vec, str):                 # embed 出错时会返回错误字符串
            print(f"第 {i} 块向量化失败：{vec}")
            return 1
        items.append({"text": c, "vec": vec})
        if i % 10 == 0 or i == len(chunks):
            print(f"  已向量化 {i}/{len(chunks)}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)

    size_mb = os.path.getsize(out_path) / 1024 / 1024
    print(f"已写入 {out_path}（{len(items)} 块，{size_mb:.1f} MB）")
    return 0


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "handbook.txt")
    out = os.path.join(HERE, "index.json")
    sys.exit(build(src, out))
