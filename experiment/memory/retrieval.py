"""
memory/retrieval.py — Chiến lược Retrieval: lưu MỌI event + embedding; lúc hỏi truy hồi top-k liên quan.

- ingest: lưu event + text đại diện; đánh dấu cần tính lại embedding.
- answer: embed câu hỏi -> cosine với mọi event -> top-k = clamp(round(pct*horizon), k_min, k_max)
          -> ghép text top-k làm context (kèm ẢNH của chính event được chọn) -> hỏi.
- Lỗi đặc trưng: truy cả bản cũ lẫn mới của 1 fact -> chọn nhầm bản cũ = regression (G5).
- Ảnh: chỉ đính ảnh của event ĐƯỢC TRUY HỒI -> không truy được event ảnh thì không thấy pixel (đo G3).
"""
from __future__ import annotations
import numpy as np
from core.types import Event
from memory.base import MemoryStrategy, render_events


class Retrieval(MemoryStrategy):
    name = "retrieval"

    def reset(self):
        self.events: list[Event] = []
        self.texts: list[str] = []
        self.vecs = None                       # ma trận embedding (n×d), tính lười
        self._dirty = True
        self.pct = float(self.params.get("top_k_percent", 0.2))
        self.k_min = int(self.params.get("k_min", 4))
        self.k_max = int(self.params.get("k_max", 10))

    def ingest(self, event: Event):
        self.events.append(event)
        self.texts.append(self._event_text(event))
        self._dirty = True                     # store đổi -> embedding cần tính lại

    def _event_text(self, e: Event) -> str:
        """Chuỗi đại diện 1 event để embedding: nội dung + caption + kết quả tool."""
        parts = [e.content]
        if e.media and e.media.get("caption"):
            parts.append(e.media["caption"])
        if e.runtime and e.runtime.get("response"):
            parts.append(str(e.runtime["response"]))
        return " | ".join(parts)

    def _ensure_vecs(self):
        """Tính (lại) embedding toàn bộ event nếu store đổi. Chuẩn hoá để cosine = tích vô hướng."""
        if self._dirty:
            embs = self.embed_llm.embed(self.texts)              # 1 call batch toàn bộ event
            v = np.array(embs, dtype=float)
            v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
            self.vecs = v
            self._dirty = False

    def _k(self) -> int:
        """top-k = clamp(round(pct * horizon), k_min, k_max)."""
        k = round(self.pct * len(self.events))
        return max(self.k_min, min(self.k_max, k))

    def answer(self, question, answer_schema, lang="en") -> dict:
        if not self.events:
            return self._ask_json("", question, answer_schema)
        self._ensure_vecs()
        qv = np.array(self.embed_llm.embed([question])[0], dtype=float)
        qv = qv / max(np.linalg.norm(qv), 1e-9)
        sims = self.vecs @ qv                                    # cosine câu hỏi với mọi event
        k = self._k()
        idx = sorted(np.argsort(-sims)[:k].tolist())            # lấy top-k rồi xếp lại theo thời gian
        picked = [self.events[i] for i in idx]
        return self._ask_json(render_events(picked), question, answer_schema,
                              self._event_images(picked))
