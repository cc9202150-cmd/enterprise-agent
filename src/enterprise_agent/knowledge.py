"""Document retrieval over the SOP / handbook markdown files.

BM25 over heading-level chunks. Chinese text is tokenised into character bigrams (plus
ASCII words such as SOLDER_BRIDGE or L3), which works well for short domain documents and
needs no embedding model download - the agent runs anywhere, including offline CI.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from importlib import resources

_ASCII = re.compile(r"[A-Za-z0-9_\-.]+")
_CJK = re.compile(r"[一-鿿]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = [w.strip(".-") for w in _ASCII.findall(text) if w.strip(".-")]
    for run in _CJK.findall(text):
        tokens += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    return tokens


@dataclass
class Chunk:
    doc_id: str
    doc_title: str
    section: str
    text: str


def load_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for entry in sorted(resources.files("enterprise_agent").joinpath("docs").iterdir(), key=lambda p: p.name):
        if not entry.name.endswith(".md"):
            continue
        lines = entry.read_text(encoding="utf-8").splitlines()
        title = lines[0].lstrip("# ").strip()
        sections: list[tuple[str, list[str]]] = [("概述", [])]
        for line in lines[1:]:
            if line.startswith("## "):
                sections.append((line[3:].strip(), []))
            else:
                sections[-1][1].append(line)
        doc_id = entry.name.removesuffix(".md")
        chunks += [Chunk(doc_id, title, name, "\n".join(body).strip())
                   for name, body in sections if "\n".join(body).strip()]
    return chunks


class DocumentIndex:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(f"{c.doc_title} {c.section} {c.text}")) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len))
            scores.append(s)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self.chunks[i], round(scores[i], 3)) for i in ranked[:top_k] if scores[i] > 0]
