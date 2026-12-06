import os
import math
import requests
from dotenv import load_dotenv

load_dotenv()
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")
SILICONFLOW_KEY = os.getenv("SILICONFLOW_API_KEY")


def split_text(text, size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start = start + size - overlap
    return chunks


def embed(text):
    resp = requests.post(
        "https://api.siliconflow.cn/v1/embeddings",
        headers={"Authorization": "Bearer " + SILICONFLOW_KEY},
        json={"model": "BAAI/bge-m3", "input": text},
        timeout=30,
    )
    if resp.status_code != 200:
        raise Exception(f"embedding 失败 {resp.status_code}：{resp.text[:120]}")
    return resp.json()["data"][0]["embedding"]


def cosine(a, b):
    dot = 0
    for i in range(len(a)):
        dot = dot + a[i] * b[i]

    len_a = 0
    for x in a:
        len_a = len_a + x * x
    len_a = math.sqrt(len_a)

    len_b = 0
    for x in b:
        len_b = len_b + x * x
    len_b = math.sqrt(len_b)

    return dot / (len_a * len_b)


def ask_once(prompt):
    resp = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={"Authorization": "Bearer " + DEEPSEEK_KEY},
        json={"model": "deepseek-flash", "max_tokens": 500,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=30,
    )
    if resp.status_code != 200:
        raise Exception(f"请求失败 {resp.status_code}：{resp.text[:120]}")
    return resp.json()["choices"][0]["message"]["content"]