"""
memory/summary.py — Chiến lược Summary: giữ 1 bản tóm tắt cuộn (rolling summary).

- ingest: gom event vào pending; cứ đủ `every` event thì gọi LLM gộp pending vào summary.
- answer: gộp nốt pending (1 lần) rồi trả lời CHỈ từ bản tóm tắt.
- Lỗi đặc trưng: nén làm mất chi tiết -> attention_dilution.
- Ảnh: chỉ giữ caption trong summary (mất pixel) -> image-only kém (KHÔNG đính ảnh).
"""
from __future__ import annotations
from core.types import Event
from memory.base import MemoryStrategy, render_events


class Summary(MemoryStrategy):
    name = "summary"

    def reset(self):
        self.summary = ""
        self.pending: list[Event] = []
        self.every = int(self.params.get("every", 6))

    def ingest(self, event: Event):
        self.pending.append(event)
        if len(self.pending) >= self.every:     # đủ 'every' event -> gộp 1 lần
            self._fold()

    def _fold(self):
        """Gộp các event pending vào bản tóm tắt bằng 1 call LLM."""
        if not self.pending:
            return
        system = ("Bạn cập nhật một BẢN TÓM TẮT tích luỹ của tiến trình agent. "
                  "Giữ lại MỌI dữ kiện quan trọng (tên, số, quyết định, thay đổi trạng thái, ràng buộc). "
                  "Trả về DUY NHẤT bản tóm tắt mới (văn xuôi ngắn gọn), không kèm lời dẫn.")
        prompt = (f"# Tóm tắt hiện tại:\n{self.summary or '(chưa có)'}\n\n"
                  f"# Event mới cần gộp:\n{render_events(self.pending)}\n\n"
                  f"# Bản tóm tắt mới:")
        self.summary = self.llm.generate(prompt, system=system).text.strip()
        self.pending = []

    def answer(self, question, answer_schema, lang="en") -> dict:
        if self.pending:
            self._fold()                         # gộp nốt phần dư (xảy ra ở probe đầu)
        return self._ask_json(self.summary, question, answer_schema)   # KHÔNG đính ảnh
