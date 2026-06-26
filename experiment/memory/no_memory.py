"""
memory/no_memory.py — Baseline "không có memory": chỉ thấy K event gần nhất.
=> event cũ rớt khỏi tầm nhìn -> nhớ kém ở đầu horizon (đường cong quên).
Ảnh: chỉ đính ảnh của K event gần nhất (cũng quên ảnh cũ).
"""
from __future__ import annotations
from core.types import Event
from memory.base import MemoryStrategy, render_events


class NoMemory(MemoryStrategy):
    name = "no_memory"

    def reset(self):
        self.buf: list[Event] = []
        self.k = int(self.params.get("k_recent", 12))

    def ingest(self, event: Event):
        self.buf.append(event)          # chỉ chứa, không xử lý gì

    def answer(self, question, answer_schema, lang="en") -> dict:
        recent = self.buf[-self.k:]     # K event cuối
        return self._ask_json(render_events(recent), question, answer_schema,
                              self._event_images(recent))
