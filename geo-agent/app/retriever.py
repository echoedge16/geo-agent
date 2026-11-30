"""轻量检索：中文按字 + 二元组切分，BM25 打分。

刻意不引入向量库与 embedding 依赖：
- 离线可跑，不需要 API Key、不需要下载模型；
- 中文短文档场景下 BM25 的召回足够稳定；
- 后续替换成向量检索时，只要保持 `search(query, top_k)` 的签名即可。
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from .config import DOCS_DIR

ASCII_RE = re.compile(r"[a-zA-Z0-9]+")
HAN_RE = re.compile(r"[\u4e00-\u9fff]+")

K1 = 1.5
B = 0.75
MAX_CHUNK = 200


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = ASCII_RE.findall(text)
    for seg in HAN_RE.findall(text):
        tokens.extend(seg)                                    # 单字
        tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))  # 二元组
    return tokens


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[dict[str, Any]]:
    """先按 Markdown 标题切段，超长段再按段落合并。

    按标题切分比定长切分更贴合制度文档：『橙色预警』不会被切到『红色预警』的块尾。
    """
    chunks: list[dict[str, Any]] = []
    for path in sorted(docs_dir.glob("*.md")):
        title = path.stem
        text = path.read_text(encoding="utf-8")
        sections: list[str] = []
        current: list[str] = []
        for line in text.splitlines():
            if line.startswith("#"):
                if current:
                    sections.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            sections.append("\n".join(current).strip())

        for section in sections:
            if len(section) < 30:  # 纯标题行不入库
                continue
            if len(section) <= MAX_CHUNK * 1.6:
                chunks.append({"doc": path.name, "title": title, "text": f"{title}\n{section}"})
                continue
            buffer = ""
            for block in section.split("\n\n"):
                if len(buffer) + len(block) <= MAX_CHUNK:
                    buffer = f"{buffer}\n{block}".strip()
                else:
                    if buffer:
                        chunks.append({"doc": path.name, "title": title, "text": f"{title}\n{buffer}"})
                    buffer = block
            if buffer:
                chunks.append({"doc": path.name, "title": title, "text": f"{title}\n{buffer}"})
    return chunks


class BM25Index:
    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks = chunks
        self.docs = [tokenize(c["text"]) for c in chunks]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for tokens in self.docs:
            counter: dict[str, int] = {}
            for t in tokens:
                counter[t] = counter.get(t, 0) + 1
            self.tf.append(counter)
            for t in counter:
                df[t] = df.get(t, 0) + 1
        n = len(self.docs)
        self.idf = {
            t: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for t, freq in df.items()
        }

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        scores: list[float] = []
        for idx, counter in enumerate(self.tf):
            score = 0.0
            dl = self.doc_len[idx] or 1
            for token in q_tokens:
                freq = counter.get(token)
                if not freq:
                    continue
                idf = self.idf.get(token, 0.0)
                denom = freq + K1 * (1 - B + B * dl / (self.avgdl or 1))
                score += idf * freq * (K1 + 1) / denom
            scores.append(score)

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for i in ranked:
            if scores[i] <= 0:
                continue
            item = dict(self.chunks[i])
            item["score"] = round(scores[i], 3)
            results.append(item)
        return results


_INDEX: BM25Index | None = None


def get_index() -> BM25Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = BM25Index(load_chunks())
    return _INDEX


def search(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    return get_index().search(query, top_k)
